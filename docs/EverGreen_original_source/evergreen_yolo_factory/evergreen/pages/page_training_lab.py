"""Training Lab — train, validate, test, predict video, export model."""
from __future__ import annotations
import streamlit as st
from pathlib import Path

from evergreen.constants import YOLO_VERSIONS_DIR, TRAINING_RUNS_DIR, ensure_dirs
from evergreen.database import list_training_runs
from evergreen.yolo_trainer import train_yolo, validate_yolo, predict_video, export_model
from evergreen.edge_extractor import extract_all_edge_features
from evergreen.edge_classifier import train_edge_classifier


def _available_yamls(task: str) -> list[Path]:
    YOLO_VERSIONS_DIR.mkdir(parents=True, exist_ok=True)
    return sorted(YOLO_VERSIONS_DIR.glob(f"*/{{task}}/data.yaml".replace("{task}", task)))


def _available_weights() -> list[Path]:
    TRAINING_RUNS_DIR.mkdir(parents=True, exist_ok=True)
    return sorted(TRAINING_RUNS_DIR.glob("**/best.pt")) + sorted(TRAINING_RUNS_DIR.glob("**/last.pt"))


def show():
    st.header("🧪 Training Lab")
    ensure_dirs()

    tab_train, tab_val, tab_predict, tab_edge, tab_export = st.tabs([
        "Train", "Validate / Test", "Predict Video", "Edge Classifier", "Export"
    ])

    # ── TRAIN ──────────────────────────────────────────────────────────────────
    with tab_train:
        st.subheader("Train YOLO")
        mode = st.radio("Mode", ["detection", "pose"], horizontal=True)
        yamls = _available_yamls(mode)
        if not yamls:
            st.warning(f"No {mode} datasets found. Build one in Dataset Builder first.")
        else:
            yaml_path = st.selectbox("Dataset YAML", yamls, format_func=lambda p: str(p))
            col1, col2, col3 = st.columns(3)
            model_size = col1.selectbox("Model size", ["nano", "small", "medium"], index=0)
            epochs = col2.number_input("Epochs", 10, 500, 50, 10)
            batch = col3.number_input("Batch size", 1, 64, 8, 1)
            col4, col5 = st.columns(2)
            patience = col4.number_input("Patience (early stop)", 5, 100, 20, 5)
            device = col5.selectbox("Device", ["cpu", "0", "mps"], index=0)
            imgsz = st.number_input("Image size", 320, 1280, 640, 32)

            st.warning("⚠️ Do NOT promise 99% accuracy. Real accuracy comes from the held-out test split only.")

            if st.button("🚀 Start Training", type="primary"):
                status_box = st.empty()
                def cb(msg): status_box.info(msg)
                with st.spinner("Training… (this may take a while on CPU)"):
                    result = train_yolo(
                        mode=mode,
                        data_yaml=str(yaml_path),
                        model_size=model_size,
                        epochs=int(epochs),
                        imgsz=int(imgsz),
                        batch=int(batch),
                        patience=int(patience),
                        device=device,
                        status_callback=cb,
                    )
                if "error" in result:
                    st.error(result["error"])
                else:
                    st.success(f"Training complete! Run ID: `{result['run_id']}`")
                    st.code(result["command"])
                    st.info(f"Best weights: `{result['best_pt']}`")

        st.markdown("---")
        st.subheader("Past training runs")
        runs = list_training_runs()
        if runs:
            st.dataframe([{
                "run_id": r["run_id"], "type": r["run_type"],
                "status": r["status"], "started": r["started_at"],
                "best_pt": r.get("best_pt_path", ""),
            } for r in runs], use_container_width=True)
        else:
            st.info("No runs yet.")

    # ── VALIDATE / TEST ────────────────────────────────────────────────────────
    with tab_val:
        st.subheader("Validate or Test")
        weights = _available_weights()
        if not weights:
            st.warning("No trained model weights found. Train a model first.")
        else:
            model_path = st.selectbox("Model weights", weights, format_func=lambda p: str(p))
            mode2 = st.radio("Dataset task", ["detection", "pose"], horizontal=True, key="val_mode")
            yamls2 = _available_yamls(mode2)
            yaml_path2 = st.selectbox("YAML", yamls2, format_func=lambda p: str(p), key="val_yaml")
            split = st.radio("Split", ["val", "test"], horizontal=True)
            device2 = st.selectbox("Device", ["cpu", "0", "mps"], index=0, key="val_device")

            if st.button("▶️ Run validation", type="primary"):
                with st.spinner("Validating…"):
                    result = validate_yolo(str(model_path), str(yaml_path2), split=split, device=device2)
                if "error" in result:
                    st.error(result["error"])
                else:
                    st.success("Validation complete")
                    st.json(result)

    # ── PREDICT VIDEO ──────────────────────────────────────────────────────────
    with tab_predict:
        st.subheader("Predict on a new video")
        weights3 = _available_weights()
        if not weights3:
            st.warning("No trained weights found.")
        else:
            model_path3 = st.selectbox("Model weights", weights3, format_func=lambda p: str(p), key="pred_model")
            video_file = st.file_uploader("Upload video to classify", type=["mp4", "mov", "avi", "webm"])
            conf = st.slider("Confidence threshold", 0.1, 0.9, 0.25, 0.05)
            device3 = st.selectbox("Device", ["cpu", "0", "mps"], index=0, key="pred_device")

            if video_file and st.button("🎯 Predict", type="primary"):
                import tempfile, os
                with tempfile.NamedTemporaryFile(delete=False, suffix=Path(video_file.name).suffix) as tmp:
                    tmp.write(video_file.read())
                    tmp_path = tmp.name
                status_box = st.empty()
                def cb2(msg): status_box.info(msg)
                with st.spinner("Running inference…"):
                    result = predict_video(str(model_path3), tmp_path, conf_threshold=conf, device=device3, status_callback=cb2)
                os.unlink(tmp_path)
                if "error" in result:
                    st.error(result["error"])
                else:
                    st.success("Prediction complete")
                    col1, col2 = st.columns(2)
                    col1.metric("Early decision", result["early_class"], f"{result['early_conf']:.0%}")
                    col2.metric("Final decision", result["final_class"], f"{result['final_conf']:.0%}")
                    st.caption(f"Early: {result['early_decision']} | Final: {result['final_decision']}")
                    st.info(f"Analysed {result['total_frames']} frames. {len(result['frame_votes'])} detections.")

    # ── EDGE CLASSIFIER ────────────────────────────────────────────────────────
    with tab_edge:
        st.subheader("Edge Feature Classifier")
        st.caption("Extract Canny/Hough edge features from all selected annotated frames, then train a Random Forest classifier on them.")

        if st.button("🔍 Extract edge features from all annotated frames"):
            with st.spinner("Extracting…"):
                try:
                    out = extract_all_edge_features()
                    st.success(f"Saved to `{out}`")
                except Exception as e:
                    st.error(f"Extraction failed: {e}")

        if st.button("🌲 Train edge classifier"):
            with st.spinner("Training Random Forest…"):
                result = train_edge_classifier()
            if "error" in result:
                st.error(result["error"])
            else:
                st.success(f"Edge classifier saved to `{result['model_path']}`")
                st.json(result["report"])

    # ── EXPORT ────────────────────────────────────────────────────────────────
    with tab_export:
        st.subheader("Export model")
        weights4 = _available_weights()
        if not weights4:
            st.warning("No trained weights found.")
        else:
            model_path4 = st.selectbox("Model weights", weights4, format_func=lambda p: str(p), key="exp_model")
            formats = st.multiselect("Export formats", ["onnx", "ncnn", "tflite", "coreml"], default=["onnx"])
            device4 = st.selectbox("Device", ["cpu", "0", "mps"], index=0, key="exp_device")

            if st.button("📦 Export", type="primary"):
                with st.spinner("Exporting…"):
                    result = export_model(str(model_path4), formats, device=device4)
                if "error" in result:
                    st.error(result["error"])
                else:
                    st.success("Exported!")
                    st.json(result)
