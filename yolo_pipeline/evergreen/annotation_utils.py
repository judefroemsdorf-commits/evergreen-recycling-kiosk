from __future__ import annotations
from pathlib import Path
import json

from .constants import CLASSES, CLASS_TO_ID, KEYPOINT_SCHEMA, ANNOTATIONS_DIR, make_annotation_id, atomic_write_json
from .database import save_annotation_record, get_annotation, update_frame


def clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def normalise_keypoints(class_label: str, keypoints: list[dict]) -> list[dict]:
    by_idx = {int(k.get("index", k.get("kp_index", -1))): k for k in keypoints}
    out = []
    for schema in KEYPOINT_SCHEMA:
        i = int(schema["index"])
        k = by_idx.get(i, {})
        applicable = (
            (class_label == "PET_bottle" and schema["pet"]) or
            (class_label == "aluminum_can" and schema["can"])
        )
        vis = int(k.get("visibility", 0)) if applicable else 0
        x = clamp01(k.get("x", k.get("x_norm", 0))) if vis else 0.0
        y = clamp01(k.get("y", k.get("y_norm", 0))) if vis else 0.0
        out.append({"index": i, "name": schema["name"], "x": x, "y": y, "visibility": vis})
    return out


def save_annotation_full(sample_id: str, frame_id: str, class_label: str, bbox_norm: tuple[float, float, float, float],
                         keypoints: list[dict], admin_notes: str = "", is_selected: bool = True,
                         is_side_facing: bool = True, category: str = "", frame_path: str = "") -> str:
    if class_label not in CLASSES:
        raise ValueError(f"Unknown class label: {class_label}")
    cx, cy, w, h = [clamp01(v) for v in bbox_norm]
    ann_id = make_annotation_id(frame_id)
    kps = normalise_keypoints(class_label, keypoints)
    ann = {
        "annotation_id": ann_id, "sample_id": sample_id, "frame_id": frame_id,
        "class_label": class_label, "bbox_cx": cx, "bbox_cy": cy, "bbox_w": w, "bbox_h": h,
        "is_selected": int(is_selected), "is_side_facing": int(is_side_facing),
        "admin_notes": admin_notes, "frame_path": frame_path, "category": category,
        "keypoints": kps,
    }
    save_annotation_record(ann, kps)
    update_frame(frame_id, is_selected=int(is_selected), is_side_facing=int(is_side_facing))
    atomic_write_json(ANNOTATIONS_DIR / f"{frame_id}.json", ann)
    return ann_id


def load_annotation_for_frame(frame_id: str) -> dict | None:
    return get_annotation(frame_id)


def export_yolo_detection_label(annotation: dict, out_path: str | Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cls_id = CLASS_TO_ID[annotation["class_label"]]
    line = f"{cls_id} {annotation['bbox_cx']:.6f} {annotation['bbox_cy']:.6f} {annotation['bbox_w']:.6f} {annotation['bbox_h']:.6f}\n"
    out_path.write_text(line, encoding="utf-8")
    return out_path


def export_yolo_pose_label(annotation: dict, out_path: str | Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cls_id = CLASS_TO_ID[annotation["class_label"]]
    values = [cls_id, annotation["bbox_cx"], annotation["bbox_cy"], annotation["bbox_w"], annotation["bbox_h"]]
    kps = annotation.get("keypoints") or []
    by_idx = {int(k.get("index", k.get("kp_index", -1))): k for k in kps}
    for schema in KEYPOINT_SCHEMA:
        k = by_idx.get(int(schema["index"]), {})
        v = int(k.get("visibility", 0))
        x = float(k.get("x", k.get("x_norm", 0))) if v else 0.0
        y = float(k.get("y", k.get("y_norm", 0))) if v else 0.0
        values.extend([x, y, v])
    out_path.write_text(" ".join([str(values[0])] + [f"{float(v):.6f}" if i != 0 else str(v) for i, v in enumerate(values[1:], start=1)]) + "\n", encoding="utf-8")
    return out_path


def build_annotation_from_row(row: dict) -> dict:
    return row
