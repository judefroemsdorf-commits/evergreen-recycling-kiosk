"""Kid Collection page — Amazeum-facing data collection interface.

Kids (or volunteers) upload a short video of an item entering the bin,
answer three simple questions, and hit Submit. Everything saves to SQLite
immediately. Reload-safe.
"""
from __future__ import annotations
import streamlit as st
import tempfile
from pathlib import Path

from evergreen.constants import (
    KID_BRANDS, KID_LIQUIDS, KID_MATERIALS, KID_MATERIAL_MAP,
    RAW_VIDEOS_DIR, new_sample_id, ensure_dirs,
)
from evergreen.database import (
    create_sample, save_kid_answer, update_sample_status,
    get_sample, list_samples,
)
from evergreen.video_processor import extract_frames


def show():
    st.header("♻️ Drop It In!")
    st.caption("Help EverGreen learn! Film something going into the bin, answer 3 questions, and hit Submit.")

    # ── Submission form ────────────────────────────────────────────────────────
    with st.form("kid_collection_form", clear_on_submit=True):
        st.subheader("Step 1 — Upload your video")
        video_file = st.file_uploader(
            "Record a short video of the item dropping in and upload it here",
            type=["mp4", "mov", "avi", "webm"],
            help="5–15 seconds is perfect. Hold the camera steady at the side of the chute.",
        )

        st.subheader("Step 2 — Answer 3 quick questions")
        col1, col2 = st.columns(2)
        with col1:
            material = st.radio(
                "What is it?",
                KID_MATERIALS,
                index=0,
                help="Pick the closest option.",
            )
        with col2:
            liquid_level = st.radio(
                "How much liquid is inside?",
                KID_LIQUIDS,
                index=0,
            )

        brand = st.selectbox(
            "What brand is it? (optional — best guess is fine)",
            ["Skip / Not sure"] + KID_BRANDS,
            index=0,
        )

        submitted = st.form_submit_button("✅ Submit Drop", use_container_width=True, type="primary")

    if submitted:
        if video_file is None:
            st.error("Please upload a video first!")
            st.stop()

        ensure_dirs()
        sample_id = new_sample_id("eg")

        # Save video to disk
        RAW_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
        suffix = Path(video_file.name).suffix or ".mp4"
        video_path = RAW_VIDEOS_DIR / f"{sample_id}{suffix}"
        video_path.write_bytes(video_file.read())

        # Save to DB
        create_sample(sample_id, str(video_path), status="video_saved")
        brand_clean = brand if brand != "Skip / Not sure" else "unknown"
        material_class = KID_MATERIAL_MAP.get(material, "trash_unknown")
        save_kid_answer(sample_id, material, liquid_level, brand_clean, material_class)
        update_sample_status(sample_id, "kid_answer_saved", video_path=str(video_path))

        # Extract frames in background
        with st.spinner("Processing video frames…"):
            try:
                frames = extract_frames(sample_id, str(video_path), max_frames=80)
                st.success(f"✅ Saved! Sample **{sample_id}** — {len(frames)} frames extracted.")
                st.balloons()
            except Exception as e:
                st.warning(f"Video saved but frame extraction failed: {e}. Admin can retry in Review.")

    # ── Recent submissions ─────────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("Recent submissions")
    samples = list_samples()
    if not samples:
        st.info("No submissions yet. Be the first!")
    else:
        display = []
        for s in samples[:20]:
            display.append({
                "ID": s["sample_id"],
                "Status": s["status"],
                "Frames": s.get("frame_count", 0),
                "Created": s["created_at"],
            })
        st.dataframe(display, use_container_width=True)
