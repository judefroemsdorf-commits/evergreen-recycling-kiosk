"""Admin Review page — approve/reject samples, select frames, handle blurry keeps."""
from __future__ import annotations
import streamlit as st
from pathlib import Path

from evergreen.constants import CLASSES, ensure_dirs
from evergreen.database import (
    list_samples, get_sample, get_frames, get_kid_answer, get_admin_review,
    save_admin_review, update_frame, update_sample_status,
)
from evergreen.video_processor import extract_frames


def show():
    st.header("🔬 Admin Review")
    st.caption("Approve or reject samples. Select which frames go to annotation. Mark blurry frames to keep as training evidence.")

    ensure_dirs()
    samples = list_samples()
    if not samples:
        st.info("No samples yet. Collect some data in Kid Collection first.")
        return

    # Filter to samples needing attention
    pending = [s for s in samples if s["status"] not in ("exported", "trained", "tested")]
    st.metric("Samples pending review", len(pending))

    sample_ids = [s["sample_id"] for s in samples]
    selected_id = st.selectbox("Select sample to review", sample_ids, format_func=lambda x: x)

    if not selected_id:
        return

    sample = get_sample(selected_id)
    kid = get_kid_answer(selected_id)
    existing_review = get_admin_review(selected_id)
    frames = get_frames(selected_id)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"**Status:** `{sample['status']}`")
        st.markdown(f"**Video:** `{sample.get('video_path', 'N/A')}`")
        st.markdown(f"**Frames extracted:** {sample.get('frame_count', len(frames))}")
    with col2:
        if kid:
            st.markdown(f"**Kid said:** {kid.get('material')} / {kid.get('liquid_level')} / {kid.get('brand')}")
            st.markdown(f"**Mapped class:** `{kid.get('material_class_guess')}`")

    # Re-extract frames if none
    if not frames and sample.get("video_path"):
        if st.button("⚙️ Extract frames now"):
            with st.spinner("Extracting…"):
                try:
                    frames = extract_frames(selected_id, sample["video_path"])
                    st.success(f"Extracted {len(frames)} frames.")
                    st.rerun()
                except Exception as e:
                    st.error(f"Extraction failed: {e}")

    st.markdown("---")
    st.subheader("Review decision")

    with st.form(f"review_{selected_id}"):
        approved = st.checkbox(
            "✅ Approve this sample",
            value=bool(existing_review.get("approved", False)) if existing_review else False,
        )
        corrected_class = st.selectbox(
            "Correct class (override kid answer if needed)",
            CLASSES,
            index=CLASSES.index(kid.get("material_class_guess", "trash_unknown"))
            if kid and kid.get("material_class_guess") in CLASSES else 0,
        )
        is_side_facing = st.checkbox(
            "Side-facing view (item visible from the side as intended)",
            value=bool(existing_review.get("is_side_facing", True)) if existing_review else True,
        )
        notes = st.text_area("Admin notes", value=existing_review.get("notes", "") if existing_review else "")
        save_review = st.form_submit_button("💾 Save review", type="primary")

    if save_review:
        save_admin_review(selected_id, approved, corrected_class, is_side_facing, notes)
        new_status = "admin_approved" if approved else "admin_review_pending"
        update_sample_status(selected_id, new_status)
        st.success("Review saved.")
        st.rerun()

    # Frame browser
    if frames:
        st.markdown("---")
        st.subheader(f"Frames ({len(frames)} total)")
        st.caption("Select frames for annotation. Keep blurry motion frames as training evidence (they teach the model to handle blur).")

        cols_per_row = 4
        for row_start in range(0, min(len(frames), 40), cols_per_row):
            row_frames = frames[row_start:row_start + cols_per_row]
            cols = st.columns(cols_per_row)
            for col, fr in zip(cols, row_frames):
                with col:
                    fpath = Path(fr.get("file_path", ""))
                    if fpath.exists():
                        st.image(str(fpath), caption=f"{fr['category']} | blur={fr['blur_score']:.0f}", use_container_width=True)
                    else:
                        st.caption(f"[no image] {fr['frame_id']}")

                    is_sel = st.checkbox("Select", value=bool(fr.get("is_selected")), key=f"sel_{fr['frame_id']}")
                    is_blurry = st.checkbox("Keep blurry", value=bool(fr.get("is_blurry_keep")), key=f"blur_{fr['frame_id']}")
                    is_rej = st.checkbox("Reject", value=bool(fr.get("is_rejected")), key=f"rej_{fr['frame_id']}")

                    if st.button("Save", key=f"savefr_{fr['frame_id']}"):
                        update_frame(
                            fr["frame_id"],
                            is_selected=int(is_sel),
                            is_blurry_keep=int(is_blurry),
                            is_rejected=int(is_rej),
                        )
                        st.success("✓")
