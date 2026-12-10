from __future__ import annotations
from pathlib import Path
import json
import streamlit as st
import cv2

from evergreen.constants import YOLO_VERSIONS_DIR, ensure_dirs
from evergreen.database import init_db, list_samples, list_annotations, get_selected_frames, get_annotation
from evergreen.dataset_builder import build_yolo_datasets
from evergreen.edge_extractor import extract_edge_features, extract_all_edge_features


def show():
    st.title("🗃️ YOLO Dataset Builder")
    ensure_dirs(); init_db()
    samples = list_samples()
    annotated_samples = []
    for s in samples:
        anns = list_annotations(s["sample_id"])
        if anns:
            annotated_samples.append((s["sample_id"], len(anns)))
    c1, c2, c3 = st.columns(3)
    c1.metric("Total samples", len(samples)); c2.metric("Annotated samples", len(annotated_samples)); c3.metric("Annotated frames", sum(c for _, c in annotated_samples))
    st.warning("Split is by sample_id/video, not by frame. This prevents fake high accuracy.")

    st.markdown("### Existing dataset versions")
    versions = sorted(YOLO_VERSIONS_DIR.glob("dataset_v*"))
    if not versions:
        st.info("No datasets built yet.")
    else:
        for v in reversed(versions):
            with st.expander(v.name):
                meta = v / "build_meta.json"
                if meta.exists():
                    st.json(json.loads(meta.read_text()))
                st.code(f"{v}/detection/data.yaml\n{v}/pose/data.yaml")

    st.markdown("### Edge features")
    if st.button("Extract edge features for selected frames", use_container_width=True):
        out = extract_all_edge_features()
        st.success(f"Saved `{out}`")

    st.markdown("### Build settings")
    a,b,c = st.columns(3)
    train = a.slider("Train", 0.5, 0.9, 0.70, 0.05)
    val = b.slider("Val", 0.05, 0.3, 0.15, 0.05)
    test = c.slider("Test", 0.05, 0.3, 0.15, 0.05)
    seed = st.number_input("Random seed", 0, 99999, 42)
    if abs((train+val+test)-1) > 0.01:
        st.error(f"Ratios must add to 1.0. Current total: {train+val+test:.2f}")
    if st.button("🔨 Build detection + pose YOLO datasets", type="primary", use_container_width=True):
        result = build_yolo_datasets((train, val, test), int(seed), True)
        if "error" in result:
            st.error(result["error"])
        else:
            st.success(f"Built `{result['version']}`")
            c1,c2,c3 = st.columns(3)
            c1.metric("Train videos", len(result["train_ids"])); c2.metric("Val videos", len(result["val_ids"])); c3.metric("Test videos", len(result["test_ids"]))
            st.code(f"python scripts/run.py train_detection --version {result['version']} --epochs 100\npython scripts/run.py train_pose --version {result['version']} --epochs 100", language="bash")
