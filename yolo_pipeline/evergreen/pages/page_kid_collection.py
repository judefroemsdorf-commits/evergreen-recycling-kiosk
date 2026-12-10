from __future__ import annotations
from pathlib import Path
from datetime import datetime
import streamlit as st

from evergreen.constants import KID_MATERIALS, KID_LIQUIDS, KID_BRANDS, KID_MATERIAL_MAP, RAW_VIDEOS_DIR, ANNOTATIONS_DIR, new_sample_id, atomic_write_json, ensure_dirs
from evergreen.database import init_db, create_sample, save_kid_answer, update_sample_status
from evergreen.video_processor import extract_frames


def show():
    st.title("♻️ Kid Collection Mode")
    st.subheader("Drop something in the bin, upload the short video, and answer 3 easy questions.")
    ensure_dirs(); init_db()

    uploaded = st.file_uploader("Upload 2–4 second falling-object video", type=["mp4", "mov", "m4v", "avi"])
    col1, col2 = st.columns(2)
    with col1:
        material = st.radio("What did you drop?", KID_MATERIALS, index=0)
        liquid = st.radio("Was there liquid inside?", KID_LIQUIDS, index=0)
    with col2:
        brand = st.selectbox("What brand was it?", KID_BRANDS)
        max_frames = st.number_input("Max frames to extract", 20, 200, 80, 10, help="Admin can keep/reject frames later.")

    if uploaded is None:
        st.info("Upload a video to start. The app saves the raw video and extracted frames immediately.")
        return

    st.video(uploaded)
    if st.button("🚀 Submit My Drop", type="primary", use_container_width=True):
        with st.spinner("Saving video, answers, and frames..."):
            sid = new_sample_id()
            ext = Path(uploaded.name).suffix.lower() or ".mp4"
            RAW_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
            video_path = RAW_VIDEOS_DIR / f"{sid}{ext}"
            video_path.write_bytes(uploaded.getbuffer())
            create_sample(sid, str(video_path), "video_saved")
            guess = KID_MATERIAL_MAP.get(material, "trash_unknown")
            save_kid_answer(sid, material, liquid, brand, guess)
            update_sample_status(sid, "kid_answer_saved", video_path=str(video_path))
            atomic_write_json(ANNOTATIONS_DIR / f"{sid}_kid_answer.json", {
                "sample_id": sid, "video_path": str(video_path), "material": material,
                "liquid_level": liquid, "brand": brand, "material_class_guess": guess,
                "saved_at": datetime.utcnow().isoformat(timespec="seconds"),
            })
            frames = extract_frames(sid, video_path, max_frames=int(max_frames))
            update_sample_status(sid, "admin_review_pending", frame_count=len(frames))
        st.success(f"Saved sample `{sid}` with {len(frames)} extracted frames.")
        st.balloons()
