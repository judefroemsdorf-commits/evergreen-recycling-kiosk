from __future__ import annotations
from pathlib import Path
import streamlit as st
import cv2

from evergreen.constants import CLASSES, ensure_dirs
from evergreen.database import init_db, list_samples, get_sample, get_kid_answer, get_admin_review, get_frames, update_frame, save_admin_review, update_sample_status, update_sample_name


def show():
    st.title("🔬 Admin Review Mode")
    st.caption("Approve/reject samples and select the frames that should become training data. Every Save writes to SQLite immediately.")
    ensure_dirs(); init_db()
    samples = list_samples()
    if not samples:
        st.info("No samples yet. Use Kid Collection first.")
        return
    pending_statuses = {"admin_review_pending", "frames_extracted", "kid_answer_saved", "video_saved"}
    show_all = st.sidebar.checkbox("Show all samples", value=False)
    pool = samples if show_all else [s for s in samples if s["status"] in pending_statuses]
    if not pool:
        pool = samples
    labels = {s["sample_id"]: f"{s.get('sample_name') or s['sample_id']} ({s['sample_id']})" for s in pool}
    sid = st.sidebar.selectbox("Select sample", [s["sample_id"] for s in pool], format_func=lambda value: labels[value])
    sample = get_sample(sid)
    name = st.text_input("Sample/video name", value=sample.get("sample_name") or "", placeholder="e.g. Morning collection, camera 1")
    if st.button("Save sample name", key=f"save_name_{sid}"):
        update_sample_name(sid, name)
        st.success("Sample name saved.")
    st.markdown(f"### Sample `{sid}`")
    st.caption(f"Status: **{sample['status']}** | Created: {sample['created_at']}")
    kid = get_kid_answer(sid)
    if kid:
        c1, c2, c3 = st.columns(3)
        c1.metric("Kid said", kid.get("material", "—")); c2.metric("Liquid", kid.get("liquid_level", "—")); c3.metric("Brand", kid.get("brand", "—"))
    video_path = sample.get("video_path")
    if video_path and Path(video_path).exists():
        st.video(video_path)
    else:
        st.warning("Video file not found on disk.")

    st.markdown("---")
    st.subheader("Extracted frames")
    frames = get_frames(sid)
    if not frames:
        st.info("No frames extracted yet.")
    else:
        _frame_grid(frames)

    st.markdown("---")
    st.subheader("Admin decision")
    prev = get_admin_review(sid) or {}
    with st.form(f"review_{sid}"):
        approved = st.checkbox("Approve this sample for training", value=bool(prev.get("approved", 0)))
        corrected = st.selectbox("Corrected material class", ["(keep kid answer)"] + CLASSES, index=0)
        side = st.checkbox("Object is side-facing enough", value=bool(prev.get("is_side_facing", 1)))
        notes = st.text_area("Admin notes", value=prev.get("notes", ""))
        submitted = st.form_submit_button("💾 Save Review", type="primary")
    if submitted:
        corrected_value = corrected if corrected != "(keep kid answer)" else ""
        save_admin_review(sid, approved, corrected_value, side, notes)
        update_sample_status(sid, "admin_approved" if approved else "admin_review_pending")
        st.success("Review saved.")
        st.rerun()


def _frame_grid(frames: list[dict]):
    for category in ("early", "middle", "late"):
        group = [f for f in frames if f.get("category") == category]
        if not group:
            continue
        label = {"early": "🟢 Early frames", "middle": "🟡 Middle / motion frames", "late": "🔵 Late / stopped frames"}[category]
        st.markdown(f"**{label}** ({len(group)})")
        cols = st.columns(4)
        for i, frame in enumerate(group[:16]):
            with cols[i % 4]:
                p = Path(frame["file_path"])
                if p.exists():
                    img = cv2.imread(str(p))
                    if img is not None:
                        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        st.image(img, caption=f"f{frame['frame_number']} | {frame['frame_id']}", use_container_width=True)
                train = st.checkbox("Train", value=bool(frame.get("is_selected")), key=f"train_{frame['frame_id']}")
                reject = st.checkbox("Reject", value=bool(frame.get("is_rejected")), key=f"rej_{frame['frame_id']}")
                blurry = st.checkbox("Keep as motion/blur evidence", value=bool(frame.get("is_blurry_keep")), key=f"blur_{frame['frame_id']}")
                side = st.checkbox("Side-facing", value=bool(frame.get("is_side_facing", 1)), key=f"side_{frame['frame_id']}")
                st.caption(f"blur={float(frame.get('blur_score',0)):.0f} | motion={float(frame.get('motion_score',0)):.1f}")
                if st.button("Save frame", key=f"save_{frame['frame_id']}"):
                    update_frame(frame["frame_id"], is_selected=int(train and not reject), is_rejected=int(reject), is_blurry_keep=int(blurry), is_side_facing=int(side))
                    st.success("Saved")
