"""Annotation page — bounding box + pose/keypoint labelling with permanent SQLite/JSON save."""
from __future__ import annotations
import streamlit as st
from pathlib import Path

from evergreen.constants import (
    CLASSES, KEYPOINT_SCHEMA, default_keypoints_for_class, ensure_dirs,
)
from evergreen.database import (
    list_samples, get_frames, get_selected_frames,
    get_annotation, update_sample_status,
)
from evergreen.annotation_utils import save_annotation_full, load_annotation_for_frame


def show():
    st.header("✏️ Annotation")
    st.caption("Draw bounding boxes and place keypoints on selected frames. Saves permanently to SQLite + JSON.")

    ensure_dirs()

    # ── Sample / frame picker ──────────────────────────────────────────────────
    samples = list_samples()
    approved = [s for s in samples if s["status"] in ("admin_approved", "annotation_pending", "annotated", "dataset_built")]
    if not approved:
        st.info("No approved samples yet. Approve samples in Admin Review first.")
        return

    sample_id = st.selectbox("Select sample", [s["sample_id"] for s in approved])
    frames = get_selected_frames(sample_id)

    if not frames:
        st.warning("No selected frames for this sample. Mark frames in Admin Review first.")
        return

    frame_ids = [f["frame_id"] for f in frames]
    ann_status = {f["frame_id"]: "✅" if get_annotation(f["frame_id"]) else "⬜" for f in frames}
    frame_labels = [f"{ann_status[fid]} {fid}" for fid in frame_ids]

    frame_choice = st.selectbox("Select frame to annotate", frame_ids, format_func=lambda fid: f"{ann_status[fid]} {fid}")

    frame_data = next((f for f in frames if f["frame_id"] == frame_choice), None)
    if not frame_data:
        return

    img_path = Path(frame_data.get("file_path", ""))
    if img_path.exists():
        st.image(str(img_path), caption=f"{frame_choice} | blur={frame_data.get('blur_score', 0):.1f} | {frame_data.get('category', '')}", use_container_width=True)
    else:
        st.warning(f"Image file not found: {img_path}")

    # ── Load existing annotation ───────────────────────────────────────────────
    existing = load_annotation_for_frame(frame_choice)

    st.markdown("---")
    st.subheader("Bounding box (normalised 0–1)")
    st.caption("cx = box centre x, cy = box centre y, w = width, h = height — all as fraction of image size.")

    col1, col2, col3, col4 = st.columns(4)
    bbox_cx = col1.number_input("cx", 0.0, 1.0, float(existing["bbox_cx"]) if existing else 0.5, 0.01, key="bbox_cx")
    bbox_cy = col2.number_input("cy", 0.0, 1.0, float(existing["bbox_cy"]) if existing else 0.5, 0.01, key="bbox_cy")
    bbox_w  = col3.number_input("w",  0.01, 1.0, float(existing["bbox_w"])  if existing else 0.4,  0.01, key="bbox_w")
    bbox_h  = col4.number_input("h",  0.01, 1.0, float(existing["bbox_h"])  if existing else 0.6,  0.01, key="bbox_h")

    class_label = st.selectbox(
        "Class label",
        CLASSES,
        index=CLASSES.index(existing["class_label"]) if existing and existing["class_label"] in CLASSES else 0,
    )

    is_side_facing = st.checkbox("Side-facing view", value=bool(existing.get("is_side_facing", True)) if existing else True)
    admin_notes = st.text_input("Notes (optional)", value=existing.get("admin_notes", "") if existing else "")

    # ── Keypoints ─────────────────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("Keypoints (10 global slots)")
    st.caption("Set visibility=0 for slots not applicable to this class. x/y are 0–1 fractions.")

    existing_kps = {int(k.get("index", k.get("kp_index", -1))): k for k in (existing.get("keypoints") or [])} if existing else {}
    kp_values = []
    defaults = {kp["index"]: kp for kp in default_keypoints_for_class(class_label)}

    for schema in KEYPOINT_SCHEMA:
        idx = schema["index"]
        applicable = (
            (class_label == "PET_bottle" and schema["pet"]) or
            (class_label == "aluminum_can" and schema["can"])
        )
        ek = existing_kps.get(idx, {})
        default_vis = 2 if applicable else 0
        with st.expander(f"KP {idx}: {schema['name']}" + (" ✓" if applicable else " (N/A for this class)"), expanded=False):
            c1, c2, c3 = st.columns(3)
            vis = c1.selectbox("Visibility", [0, 1, 2], index=int(ek.get("visibility", default_vis)), key=f"vis_{idx}")
            x = c2.number_input("x", 0.0, 1.0, float(ek.get("x", ek.get("x_norm", 0.5))), 0.01, key=f"x_{idx}", disabled=(vis == 0))
            y = c3.number_input("y", 0.0, 1.0, float(ek.get("y", ek.get("y_norm", 0.5))), 0.01, key=f"y_{idx}", disabled=(vis == 0))
        kp_values.append({"index": idx, "name": schema["name"], "x": x if vis else 0.0, "y": y if vis else 0.0, "visibility": vis})

    # ── Save ──────────────────────────────────────────────────────────────────
    if st.button("💾 Save annotation", type="primary", use_container_width=True):
        try:
            ann_id = save_annotation_full(
                sample_id=sample_id,
                frame_id=frame_choice,
                class_label=class_label,
                bbox_norm=(bbox_cx, bbox_cy, bbox_w, bbox_h),
                keypoints=kp_values,
                admin_notes=admin_notes,
                is_selected=True,
                is_side_facing=is_side_facing,
                category=frame_data.get("category", ""),
                frame_path=str(img_path),
            )
            update_sample_status(sample_id, "annotated")
            st.success(f"Saved annotation `{ann_id}`")
        except Exception as e:
            st.error(f"Save failed: {e}")

    # ── Progress bar ──────────────────────────────────────────────────────────
    annotated = sum(1 for fid in frame_ids if get_annotation(fid))
    st.progress(annotated / max(1, len(frame_ids)), text=f"{annotated}/{len(frame_ids)} frames annotated")
