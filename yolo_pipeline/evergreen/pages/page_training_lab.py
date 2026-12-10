from __future__ import annotations
from pathlib import Path
import streamlit as st
import pandas as pd

from evergreen.constants import YOLO_VERSIONS_DIR, ensure_dirs
from evergreen.database import init_db, list_training_runs
from evergreen.yolo_trainer import train_yolo, validate_yolo, predict_video, export_model
from evergreen.edge_classifier import train_edge_classifier


def show():
    st.title("🧪 Training Lab")
    ensure_dirs(); init_db()
    tabs = st.tabs(["🏋️ Train", "📊 Validate/Test", "🎯 Predict Video", "📦 Export Model", "🌿 Edge Classifier", "📜 History"])
    with tabs[0]:
        versions = sorted(YOLO_VERSIONS_DIR.glob("dataset_v*"))
        if not versions:
            st.warning("No dataset versions yet. Build a dataset first.")
        else:
            names = [v.name for v in versions]
            version = st.selectbox("Dataset version", names, index=len(names)-1)
            mode = st.radio("Mode", ["detection", "pose"], horizontal=True)
            data_yaml = YOLO_VERSIONS_DIR / version / mode / "data.yaml"
            st.code(str(data_yaml))
            c1,c2 = st.columns(2)
            with c1:
                model_size = st.selectbox("Model size", ["nano", "small", "medium"], index=0)
                epochs = st.number_input("Epochs", 1, 500, 50, 5)
                imgsz = st.selectbox("Image size", [320,416,640,960,1280], index=2)
            with c2:
                batch = st.number_input("Batch", 1, 128, 8, 1)
                patience = st.number_input("Patience", 1, 100, 20, 1)
                device = st.selectbox("Device", ["cpu", "mps", "cuda", "0"], index=0)
            run_name = st.text_input("Run name optional")
            if st.button(f"Train YOLO {mode}", type="primary", use_container_width=True):
                box = st.empty()
                def cb(m): box.info(m)
                res = train_yolo(mode, str(data_yaml), model_size, int(epochs), int(imgsz), int(batch), int(patience), device, run_name or None, cb)
                if "error" in res: st.error(res["error"])
                else:
                    st.success("Training complete")
                    st.json(res)
    with tabs[1]:
        model = st.text_input("best.pt path")
        yaml_path = st.text_input("data.yaml path")
        split = st.radio("Split", ["val", "test"], horizontal=True)
        imgsz = st.number_input("Image size", 320, 1280, 640, 32, key="val_imgsz")
        device = st.selectbox("Device", ["cpu", "mps", "cuda", "0"], key="val_device")
        if st.button("Evaluate", type="primary", use_container_width=True):
            if not model or not Path(model).exists(): st.error("Model path not found.")
            elif not yaml_path or not Path(yaml_path).exists(): st.error("data.yaml not found.")
            else:
                metrics = validate_yolo(model, yaml_path, split, int(imgsz), device)
                if "error" in metrics: st.error(metrics["error"])
                else:
                    st.success("Evaluation complete")
                    c1,c2 = st.columns(2); c1.metric("mAP@0.5", f"{metrics.get('map50',0):.3f}"); c2.metric("mAP@0.5:0.95", f"{metrics.get('map50_95',0):.3f}")
                    if metrics.get("per_class"): st.dataframe(pd.DataFrame(metrics["per_class"].items(), columns=["Class","AP"]), use_container_width=True)
                    st.warning("Real accuracy must come from the held-out test split of new sample_ids/videos.")
    with tabs[2]:
        model = st.text_input("Model path", key="pred_model")
        video = st.file_uploader("Upload new falling video", type=["mp4","mov","m4v","avi"])
        conf = st.slider("Confidence", 0.05, 0.95, 0.25, 0.05)
        device = st.selectbox("Device", ["cpu", "mps", "cuda", "0"], key="pred_dev")
        if st.button("Run prediction", type="primary", use_container_width=True):
            if not model or not Path(model).exists(): st.error("Model path not found.")
            elif video is None: st.error("Upload a video.")
            else:
                import tempfile, os
                suffix = Path(video.name).suffix or ".mp4"
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(video.read()); tmp_path = tmp.name
                res = predict_video(model, tmp_path, conf, device)
                os.unlink(tmp_path)
                if "error" in res: st.error(res["error"])
                else: _show_prediction_result(res)
    with tabs[3]:
        model = st.text_input("Model path to export", key="export_model")
        formats = st.multiselect("Formats", ["onnx", "ncnn", "torchscript", "openvino"], default=["onnx"])
        imgsz = st.number_input("Image size", 320, 1280, 640, 32, key="exp_imgsz")
        device = st.selectbox("Device", ["cpu", "mps", "cuda", "0"], key="exp_dev")
        if st.button("Export", type="primary", use_container_width=True):
            res = export_model(model, formats, int(imgsz), device)
            st.json(res) if "error" not in res else st.error(res["error"])
    with tabs[4]:
        if st.button("Train optional traditional edge classifier", use_container_width=True):
            res = train_edge_classifier()
            st.json(res) if "error" not in res else st.error(res["error"])
    with tabs[5]:
        runs = list_training_runs()
        if not runs: st.info("No runs yet.")
        for r in runs:
            with st.expander(f"{r['run_id']} — {r['run_type']} — {r['status']}"):
                st.code(r.get("command", ""), language="bash")
                st.json(r)


def _show_prediction_result(result: dict):
    st.success("Prediction complete")
    c1,c2 = st.columns(2)
    with c1:
        st.subheader("Early prediction")
        st.metric("Class", result["early_class"]); st.metric("Confidence", f"{result['early_conf']:.1%}")
        st.info(result["early_decision"])
    with c2:
        st.subheader("Final confirmation")
        st.metric("Class", result["final_class"]); st.metric("Confidence", f"{result['final_conf']:.1%}")
        st.info(result["final_decision"])
    st.warning("Safety rule: early prediction can prepare the gate, but final sorting/crushing only after final confirmation.")
    votes = result.get("frame_votes", [])
    if votes:
        df = pd.DataFrame(votes)
        st.line_chart(df.set_index("frame")["confidence"])
        st.dataframe(df, use_container_width=True)
