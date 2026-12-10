from __future__ import annotations
import streamlit as st
from evergreen.constants import ensure_dirs, PROJECT_DIR
from evergreen.database import init_db, list_samples, list_training_runs, list_annotations
from evergreen.exporter import build_export_zip, get_zip_size_mb


def show():
    st.title("📤 Export Package")
    st.caption("Creates one reload-safe ZIP containing videos, frames, annotations, datasets, weights, metrics, exports, and command logs.")
    ensure_dirs(); init_db()
    c1,c2,c3 = st.columns(3)
    c1.metric("Samples", len(list_samples())); c2.metric("Annotations", len(list_annotations())); c3.metric("Training runs", len(list_training_runs()))
    include_videos = st.checkbox("Include raw videos", value=True)
    if st.button("Download Complete EverGreen Model Package", type="primary", use_container_width=True):
        with st.spinner("Building ZIP..."):
            path = build_export_zip(include_videos=include_videos, tag="complete")
        st.success(f"Created `{path}` ({get_zip_size_mb(path):.1f} MB)")
        with open(path, "rb") as f:
            st.download_button("⬇️ Download ZIP", f.read(), file_name=path.name, mime="application/zip", use_container_width=True)
    st.markdown("### Project folder")
    st.code(str(PROJECT_DIR.resolve()))
