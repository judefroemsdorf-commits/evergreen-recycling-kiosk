from __future__ import annotations
from pathlib import Path
import math
import cv2
import numpy as np
import pandas as pd

from .constants import EDGE_FEATURES_DIR, ensure_dirs


def _safe_crop(img, bbox_px):
    if bbox_px is None:
        return img
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in bbox_px]
    x1, x2 = max(0, min(x1, w-1)), max(1, min(x2, w))
    y1, y2 = max(0, min(y1, h-1)), max(1, min(y2, h))
    if x2 <= x1 or y2 <= y1:
        return img
    return img[y1:y2, x1:x2]


def compute_edge_features(img_bgr, bbox_px=None) -> dict:
    crop = _safe_crop(img_bgr, bbox_px)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if len(crop.shape) == 3 else crop
    h, w = gray.shape[:2]
    if h == 0 or w == 0:
        return {}
    blur_strength = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    edges = cv2.Canny(gray, 60, 160)
    edge_count = int((edges > 0).sum())
    edge_density = float(edge_count / max(1, h * w))
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour_ratio = 0.0
    straightness = 0.0
    top_width = bottom_width = body_width = 0.0
    if contours:
        c = max(contours, key=cv2.contourArea)
        x, y, cw, ch = cv2.boundingRect(c)
        contour_ratio = float(ch / max(1, cw))
        area = cv2.contourArea(c)
        straightness = float(area / max(1, cw * ch))
    # Width profile from edge rows.
    row_ranges = []
    for r in range(h):
        xs = np.where(edges[r] > 0)[0]
        if len(xs) > 1:
            row_ranges.append((r, int(xs.min()), int(xs.max()), int(xs.max() - xs.min())))
    if row_ranges:
        thirds = {"top": [], "mid": [], "bottom": []}
        for r, x1, x2, ww in row_ranges:
            if r < h/3:
                thirds["top"].append(ww)
            elif r < 2*h/3:
                thirds["mid"].append(ww)
            else:
                thirds["bottom"].append(ww)
        top_width = float(np.median(thirds["top"])) if thirds["top"] else 0.0
        body_width = float(np.median(thirds["mid"])) if thirds["mid"] else 0.0
        bottom_width = float(np.median(thirds["bottom"])) if thirds["bottom"] else 0.0
    top_body_ratio = float(top_width / max(1.0, body_width))
    bottom_body_ratio = float(bottom_width / max(1.0, body_width))
    neck_ratio = top_body_ratio
    # Reflection/shininess: high bright pixels and local variance.
    reflection = float((gray > 220).sum() / max(1, h*w))
    transparency = float(((gray > 40) & (gray < 230)).sum() / max(1, h*w))
    # Hough circle/rim proxy for cans.
    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=max(10, min(h,w)//4), param1=80, param2=20, minRadius=5, maxRadius=max(6, min(h,w)//2))
    hough_circle_score = 0.0 if circles is None else float(min(1.0, circles.shape[1] / 4.0))
    # Blur direction by Sobel energy balance.
    sx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    ex, ey = float(np.mean(np.abs(sx))), float(np.mean(np.abs(sy)))
    blur_direction = "horizontal" if ey > ex * 1.2 else "vertical" if ex > ey * 1.2 else "mixed"
    return {
        "canny_edge_count": edge_count,
        "edge_density": edge_density,
        "contour_height_width_ratio": contour_ratio,
        "top_width_body_width": top_body_ratio,
        "bottom_width_body_width": bottom_body_ratio,
        "neck_ratio": neck_ratio,
        "straightness_score": straightness,
        "reflection_shininess_score": reflection,
        "transparency_score": transparency,
        "hough_circle_ellipse_score": hough_circle_score,
        "blur_strength": blur_strength,
        "blur_direction": blur_direction,
    }


def extract_edge_features(img_bgr, sample_id: str, frame_id: str, bbox_px=None, class_label: str = "") -> dict:
    ensure_dirs()
    feats = compute_edge_features(img_bgr, bbox_px)
    feats.update({"sample_id": sample_id, "frame_id": frame_id, "class_label": class_label})
    out = EDGE_FEATURES_DIR / "edge_features.csv"
    df_new = pd.DataFrame([feats])
    if out.exists():
        old = pd.read_csv(out)
        old = old[old["frame_id"] != frame_id] if "frame_id" in old.columns else old
        df = pd.concat([old, df_new], ignore_index=True)
    else:
        df = df_new
    df.to_csv(out, index=False)
    return feats


def extract_all_edge_features() -> Path:
    from .database import get_selected_frames, get_annotation
    ensure_dirs()
    rows = []
    for fr in get_selected_frames():
        img = cv2.imread(fr["file_path"])
        if img is None:
            continue
        ann = get_annotation(fr["frame_id"])
        bbox_px = None
        cls = ""
        if ann:
            h, w = img.shape[:2]
            cx, cy, bw, bh = ann["bbox_cx"] * w, ann["bbox_cy"] * h, ann["bbox_w"] * w, ann["bbox_h"] * h
            bbox_px = (cx - bw/2, cy - bh/2, cx + bw/2, cy + bh/2)
            cls = ann["class_label"]
        feats = compute_edge_features(img, bbox_px)
        feats.update({"sample_id": fr["sample_id"], "frame_id": fr["frame_id"], "class_label": cls})
        rows.append(feats)
    out = EDGE_FEATURES_DIR / "edge_features.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    return out
