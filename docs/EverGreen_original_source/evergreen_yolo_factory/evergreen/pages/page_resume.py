"""Resume Work page — pick up exactly where you left off."""
from __future__ import annotations
import streamlit as st
from pathlib import Path

from evergreen.constants import ensure_dirs, STATUS_ORDER, YOLO_VERSIONS_DIR, TRAINING_RUNS_DIR
from evergreen.database import list_samples, list_annotations, list_training_runs, get_dataset_splits


def show():
    st.header("🔄 Resume Work")
    st.caption("Everything is saved permanently. Here's the current state of the project and exactly what to do next.")

    ensure_dirs()

    # ── Overall stats ──────────────────────────────────────────────────────────
    samples = list_samples()
    anns = list_annotations()
    runs = list_training_runs()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total samples", len(samples))
    col2.metric("Annotated frames", len(anns))
    col3.metric("Training runs", len(runs))
    col4.metric("Dataset versions", len(sorted(YOLO_VERSIONS_DIR.glob("dataset_v*"))) if YOLO_VERSIONS_DIR.exists() else 0)

    # ── What to do next ────────────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("What to do next")

    status_counts = {}
    for s in samples:
        status_counts[s["status"]] = status_counts.get(s["status"], 0) + 1

    needs_review = [s for s in samples if s["status"] in ("video_saved", "kid_answer_saved", "frames_extracted")]
    needs_annotation = [s for s in samples if s["status"] == "admin_approved"]
    approved_count = len([s for s in samples if s["status"] in ("admin_approved", "annotated", "dataset_built", "trained", "tested", "exported")])

    if not samples:
        st.info("👉 Start in **Kid Collection** — upload a video and answer the 3 questions.")
    elif needs_review:
        st.warning(f"👉 **Admin Review** — {len(needs_review)} sample(s) need review/approval.")
    elif needs_annotation:
        st.warning(f"👉 **Annotation** — {len(needs_annotation)} approved sample(s) need bounding boxes and keypoints.")
    elif len({a['sample_id'] for a in anns}) < 3:
        st.warning("👉 Collect at least 3 annotated samples before building a dataset.")
    elif not sorted(YOLO_VERSIONS_DIR.glob("dataset_v*")):
        st.info("👉 **Dataset Builder** — build your first YOLO dataset.")
    elif not sorted(TRAINING_RUNS_DIR.glob("**/best.pt")):
        st.info("👉 **Training Lab** — train your first model.")
    else:
        latest_run = runs[0] if runs else None
        if latest_run:
            st.success(f"✅ Latest run: `{latest_run['run_id']}` — status: `{latest_run['status']}`")
        st.info("👉 **Training Lab → Validate / Test** — check your model's real accuracy on the held-out test split.")

    # ── Sample status table ────────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("All samples")
    if samples:
        import pandas as pd
        df = pd.DataFrame([{
            "sample_id": s["sample_id"],
            "status": s["status"],
            "frames": s.get("frame_count", 0),
            "created": s["created_at"],
        } for s in samples])
        st.dataframe(df, use_container_width=True)
    else:
        st.info("No samples yet.")

    # ── Training run history ───────────────────────────────────────────────────
    if runs:
        st.markdown("---")
        st.subheader("Training run history")
        import pandas as pd
        df_runs = pd.DataFrame([{
            "run_id": r["run_id"],
            "type": r["run_type"],
            "status": r["status"],
            "dataset": r.get("dataset_version", ""),
            "started": r["started_at"],
            "ended": r.get("ended_at", ""),
            "best_pt": r.get("best_pt_path", ""),
        } for r in runs])
        st.dataframe(df_runs, use_container_width=True)

    # ── Dataset splits ─────────────────────────────────────────────────────────
    splits = get_dataset_splits()
    if splits:
        st.markdown("---")
        st.subheader("Dataset splits")
        import pandas as pd
        st.dataframe(pd.DataFrame(splits), use_container_width=True)
