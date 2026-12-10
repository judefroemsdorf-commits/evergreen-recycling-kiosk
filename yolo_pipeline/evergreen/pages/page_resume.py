from __future__ import annotations
from pathlib import Path
import streamlit as st

from evergreen.constants import ensure_dirs
from evergreen.database import init_db, list_samples, get_kid_answer, get_admin_review, list_annotations

STATUS_ICONS = {"created":"🆕","video_saved":"📹","frames_extracted":"🖼️","kid_answer_saved":"💬","admin_review_pending":"⏳","admin_approved":"✅","annotation_pending":"✏️","annotated":"🏷️","dataset_built":"🗃️","trained":"🧠","tested":"📊","exported":"📤"}


def show():
    st.title("🔄 Resume Previous Work")
    ensure_dirs(); init_db()
    samples = list_samples()
    if not samples:
        st.info("No samples yet.")
        return
    counts = {}
    for s in samples: counts[s["status"]] = counts.get(s["status"],0)+1
    cols = st.columns(min(4, len(counts)))
    for i,(status,count) in enumerate(counts.items()): cols[i%len(cols)].metric(f"{STATUS_ICONS.get(status,'❓')} {status}", count)
    statuses = sorted(counts)
    chosen = st.multiselect("Filter by status", statuses, default=statuses)
    for s in [x for x in samples if x["status"] in chosen]:
        sid = s["sample_id"]; kid = get_kid_answer(sid); review = get_admin_review(sid); anns = list_annotations(sid)
        with st.expander(f"{STATUS_ICONS.get(s['status'],'❓')} {sid} — {s['status']}"):
            c1,c2,c3 = st.columns(3)
            c1.caption(f"Created: {s['created_at']}"); c2.caption(f"Frames: {s.get('frame_count',0)}"); c3.caption(f"Annotations: {len(anns)}")
            if kid: st.caption(f"Kid: {kid.get('material')} | liquid={kid.get('liquid_level')} | brand={kid.get('brand')}")
            if review: st.caption(f"Admin approved={review.get('approved')} | class={review.get('corrected_class')} | notes={review.get('notes')}")
            st.info(_suggest(s, kid, review, anns))
            if s.get("video_path") and Path(s["video_path"]).exists(): st.video(s["video_path"])


def _suggest(sample, kid, review, anns):
    status = sample["status"]
    if status in ("created","video_saved","kid_answer_saved","frames_extracted","admin_review_pending"): return "Next: Admin Review"
    if status == "admin_approved" and not anns: return "Next: Annotation Mode"
    if status in ("admin_approved","annotated"): return "Next: Dataset Builder"
    if status == "dataset_built": return "Next: Training Lab"
    return "Continue improving data or export package."
