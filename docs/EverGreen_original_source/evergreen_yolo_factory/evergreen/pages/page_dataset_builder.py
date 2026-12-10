"""Dataset Builder page — build YOLO detection + pose datasets with video-level splits."""
from __future__ import annotations
import streamlit as st
from pathlib import Path

from evergreen.constants import YOLO_VERSIONS_DIR, ensure_dirs
from evergreen.database import list_annotations, get_dataset_splits
from evergreen.dataset_builder import build_yolo_datasets


def show():
    st.header("🗃️ Dataset Builder")
    st.caption("Builds detection and pose YOLO datasets simultaneously. Splits by video/sample_id — frames from the same video never cross train/val/test.")

    ensure_dirs()

    # ── Stats ──────────────────────────────────────────────────────────────────
    anns = list_annotations()
    selected = [a for a in anns if int(a.get("is_selected", 1)) == 1]
    sample_ids = sorted({a["sample_id"] for a in selected})

    col1, col2, col3 = st.columns(3)
    col1.metric("Annotated frames (selected)", len(selected))
    col2.metric("Unique samples/videos", len(sample_ids))
    col3.metric("Minimum for a split", "3")

    if len(sample_ids) < 3:
        st.warning("Need at least 3 annotated samples to create a train/val/test split. Annotate more data first.")

    # ── Split ratios ───────────────────────────────────────────────────────────
    st.subheader("Split ratios")
    col1, col2, col3 = st.columns(3)
    train_r = col1.slider("Train", 0.5, 0.9, 0.70, 0.05)
    val_r   = col2.slider("Val",   0.05, 0.3, 0.15, 0.05)
    test_r  = col3.slider("Test",  0.05, 0.3, 0.15, 0.05)
    total = train_r + val_r + test_r
    if abs(total - 1.0) > 0.01:
        st.warning(f"Ratios sum to {total:.2f} — they should sum to 1.0. Adjust sliders.")
    seed = st.number_input("Random seed", value=42, step=1)

    # ── Build ──────────────────────────────────────────────────────────────────
    if st.button("🏗️ Build dataset", type="primary", disabled=(len(sample_ids) < 1)):
        with st.spinner("Building YOLO datasets…"):
            try:
                result = build_yolo_datasets(
                    split_ratios=(train_r, val_r, test_r),
                    seed=int(seed),
                    force_new_version=True,
                )
                if "error" in result:
                    st.error(result["error"])
                else:
                    st.success(f"✅ Dataset **{result['version']}** built at `{result['root']}`")
                    st.json({
                        "version": result["version"],
                        "detection": result["detection_stats"],
                        "pose": result["pose_stats"],
                        "train_samples": result["train_ids"],
                        "val_samples": result["val_ids"],
                        "test_samples": result["test_ids"],
                    })
            except Exception as e:
                st.error(f"Build failed: {e}")

    # ── Existing versions ──────────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("Existing dataset versions")
    YOLO_VERSIONS_DIR.mkdir(parents=True, exist_ok=True)
    versions = sorted(YOLO_VERSIONS_DIR.glob("dataset_v*"), reverse=True)
    if not versions:
        st.info("No datasets built yet.")
    else:
        for v in versions:
            meta_path = v / "build_meta.json"
            if meta_path.exists():
                import json
                meta = json.loads(meta_path.read_text())
                with st.expander(f"📦 {v.name} — built {meta.get('built_at', '?')}"):
                    st.json(meta)
            else:
                st.markdown(f"- `{v.name}`")
