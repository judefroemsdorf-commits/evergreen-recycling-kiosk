from __future__ import annotations
from pathlib import Path
import streamlit as st
import cv2
from PIL import Image
import streamlit_drawable_canvas as drawable_canvas
from streamlit.elements.lib.image_utils import image_to_url as _streamlit_image_to_url
from streamlit.elements.lib.layout_utils import LayoutConfig


def _canvas_image_to_url(image, width, clamp, channels, output_format, image_id):
    """Bridge drawable-canvas's old API to Streamlit's media file manager."""
    return _streamlit_image_to_url(
        image, LayoutConfig(width=width), clamp, channels, output_format, image_id
    )


drawable_canvas.st_image.image_to_url = _canvas_image_to_url
st_canvas = drawable_canvas.st_canvas

from evergreen.constants import CLASSES, KEYPOINT_SCHEMA, default_keypoints_for_class, ensure_dirs
from evergreen.database import init_db, list_samples, get_selected_frames, update_sample_status
from evergreen.annotation_utils import save_annotation_full, load_annotation_for_frame


def show():
    st.title("✏️ Annotation Mode")
    st.caption("Draw a box around the object, then add keypoints if you are training a pose model.")
    ensure_dirs(); init_db()
    samples = list_samples()
    eligible = [s for s in samples if s["status"] in ("admin_approved", "annotation_pending", "annotated", "dataset_built")]
    if not eligible:
        st.info("No approved samples yet. Approve a sample in Admin Review first.")
        return
    sample_labels = {
        s["sample_id"]: f"{s.get('sample_name') or s['sample_id']} ({s['sample_id']})"
        for s in eligible
    }
    sid = st.sidebar.selectbox(
        "Sample", [s["sample_id"] for s in eligible],
        format_func=lambda sample_id: sample_labels[sample_id],
    )
    frames = get_selected_frames(sid)
    if not frames:
        st.warning("No selected training frames. Go to Admin Review and check Train on useful frames.")
        return
    idx = st.sidebar.selectbox("Frame", range(len(frames)), format_func=lambda i: f"{frames[i]['frame_id']} ({frames[i]['category']})")
    fr = frames[idx]
    img_path = Path(fr["file_path"])
    if not img_path.exists():
        st.error(f"Frame image not found: {img_path}")
        return
    img = cv2.imread(str(img_path)); img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    existing = load_annotation_for_frame(fr["frame_id"])
    default_cls = existing.get("class_label", "PET_bottle") if existing else "PET_bottle"
    class_label = st.selectbox("Class", CLASSES, index=CLASSES.index(default_cls) if default_cls in CLASSES else 0)

    st.markdown("#### Bounding box")
    e = existing or {}
    draw_w = min(900, w)
    draw_h = round(h * draw_w / w)
    canvas_bg = cv2.resize(img_rgb, (draw_w, draw_h), interpolation=cv2.INTER_AREA)
    initial_drawing = None
    if e:
        cx0, cy0, bw0, bh0 = (float(e[k]) for k in ("bbox_cx", "bbox_cy", "bbox_w", "bbox_h"))
        initial_drawing = {"version": "4.4.0", "objects": [{
            "type": "rect", "left": (cx0-bw0/2)*draw_w,
            "top": (cy0-bh0/2)*draw_h, "width": bw0*draw_w,
            "height": bh0*draw_h, "fill": "rgba(0,255,0,0.12)",
            "stroke": "#00ff00", "strokeWidth": 3, "scaleX": 1,
            "scaleY": 1, "angle": 0,
        }]}
    st.caption("Draw the box directly over the object in the frame.")
    canvas = st_canvas(
        fill_color="rgba(0, 255, 0, 0.12)", stroke_width=3,
        stroke_color="#00ff00", background_image=Image.fromarray(canvas_bg),
        update_streamlit=True, height=draw_h, width=draw_w,
        drawing_mode="rect", initial_drawing=initial_drawing,
        key=f"bbox_canvas_{fr['frame_id']}",
    )
    rects = [o for o in (canvas.json_data or {}).get("objects", []) if o.get("type") == "rect"]
    if rects:
        rect = rects[-1]
        x1p = max(0.0, float(rect.get("left", 0)))
        y1p = max(0.0, float(rect.get("top", 0)))
        x2p = min(float(draw_w), x1p + float(rect.get("width", 0))*float(rect.get("scaleX", 1)))
        y2p = min(float(draw_h), y1p + float(rect.get("height", 0))*float(rect.get("scaleY", 1)))
        cx = ((x1p+x2p)/2) / draw_w
        cy = ((y1p+y2p)/2) / draw_h
        bw = (x2p-x1p) / draw_w
        bh = (y2p-y1p) / draw_h
    elif e:
        cx, cy, bw, bh = (float(e[k]) for k in ("bbox_cx", "bbox_cy", "bbox_w", "bbox_h"))
    else:
        cx, cy, bw, bh = 0.5, 0.5, 0.0, 0.0
    preview = img_rgb.copy()

    existing_kps = {int(k.get("index", k.get("kp_index", -1))): k for k in e.get("keypoints", [])} if existing else {}
    defaults = {k["index"]: k for k in default_keypoints_for_class(class_label)}
    keypoints = []
    st.markdown("#### Keypoints")
    st.caption("Visibility: 0 = missing/not used, 2 = visible. Trash can be bbox-only.")
    for schema in KEYPOINT_SCHEMA:
        i = schema["index"]
        applicable = (class_label == "PET_bottle" and schema["pet"]) or (class_label == "aluminum_can" and schema["can"])
        old = existing_kps.get(i, defaults.get(i, {}))
        with st.expander(f"KP {i}: {schema['name']}" + ("" if applicable else " (not used)"), expanded=False):
            k1, k2, k3 = st.columns(3)
            kx = k1.number_input(f"x {i}", 0.0, 1.0, float(old.get("x", old.get("x_norm", 0.5))), 0.01, key=f"kx_{fr['frame_id']}_{i}", disabled=not applicable)
            ky = k2.number_input(f"y {i}", 0.0, 1.0, float(old.get("y", old.get("y_norm", 0.5))), 0.01, key=f"ky_{fr['frame_id']}_{i}", disabled=not applicable)
            old_vis = int(old.get("visibility", 0)) if applicable else 0
            vis = k3.selectbox(f"visibility {i}", [0,2], index=1 if old_vis == 2 else 0, key=f"vis_{fr['frame_id']}_{i}", disabled=not applicable)
        if applicable and vis == 2:
            cv2.circle(preview, (int(kx*w), int(ky*h)), 5, (255,0,0), -1)
            cv2.putText(preview, str(i), (int(kx*w)+6, int(ky*h)+4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,0,0), 1)
        keypoints.append({"index": i, "name": schema["name"], "x": kx if applicable else 0, "y": ky if applicable else 0, "visibility": vis if applicable else 0})

    st.image(preview, caption=f"{fr['frame_id']} — box preview", use_container_width=True)
    side = st.checkbox("Object is side-facing", value=bool(e.get("is_side_facing", fr.get("is_side_facing", 1))))
    use = st.checkbox("Use this annotation for training", value=bool(e.get("is_selected", 1)))
    notes = st.text_area("Notes", value=e.get("admin_notes", ""))
    if st.button("💾 Save Annotation", type="primary", use_container_width=True):
        if bw <= 0 or bh <= 0:
            st.error("Draw a rectangle around the object before saving.")
            return
        ann_id = save_annotation_full(sid, fr["frame_id"], class_label, (cx, cy, bw, bh), keypoints, notes, use, side, fr.get("category", ""), str(img_path))
        update_sample_status(sid, "annotated")
        st.success(f"Saved annotation `{ann_id}` to SQLite and JSON backup.")
