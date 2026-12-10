"""Camera-angle correction for a camera that is not looking straight down.

The AI models were trained on pictures taken from directly above the bin. When
the camera is mounted off-centre and tilted, the bin floor shows up as a
lopsided four-sided shape. Staff mark the four corners of the bin floor once;
OpenCV then stretches every camera frame so that shape becomes a rectangle
again — as if the camera were overhead — before any model sees it.

This straightens the *floor*. Tall items still show a bit of their side, which
no flat stretch can undo, so for a steep tilt (more than roughly 30 degrees)
the models should also be retrained on pictures from the real camera position.

No Streamlit in here, so it can be tested on its own.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

# Corner order: top-left, top-right, bottom-right, bottom-left, each (x, y) as a
# fraction of the picture width / height.
DEFAULT_VIEW = {"enabled": False,
                "corners": [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]]}

_cache: dict = {}   # path -> (mtime, view)


def valid_corners(corners) -> bool:
    """Four points forming a sensible (convex, not tiny) shape."""
    try:
        pts = np.array(corners, dtype=np.float32)
    except Exception:
        return False
    if pts.shape != (4, 2) or not np.isfinite(pts).all():
        return False
    # Going round 1 -> 2 -> 3 -> 4 must always turn the same way (no crossing, no dents).
    turns = []
    for i in range(4):
        a, b, c = pts[i], pts[(i + 1) % 4], pts[(i + 2) % 4]
        turns.append(float((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])))
    same_way = all(t > 0 for t in turns) or all(t < 0 for t in turns)
    return same_way and cv2.contourArea(pts) > 0.01


def load_view(path: Path) -> dict:
    """Read the saved setting (cached until the file changes)."""
    try:
        mtime = path.stat().st_mtime
        hit = _cache.get(str(path))
        if hit and hit[0] == mtime:
            return hit[1]
        data = json.loads(path.read_text())
        view = {"enabled": bool(data.get("enabled")), "corners": data.get("corners")}
        if not valid_corners(view["corners"]):
            view = dict(DEFAULT_VIEW)
        _cache[str(path)] = (mtime, view)
        return view
    except Exception:
        return dict(DEFAULT_VIEW)


def save_view(path: Path, view: dict) -> None:
    try:
        path.write_text(json.dumps({"enabled": bool(view["enabled"]), "corners": view["corners"]}))
    except Exception:
        pass   # best-effort; never let it break the kiosk


def homography(corners, width: int, height: int) -> np.ndarray:
    """Matrix that maps the marked floor shape onto a rectangle of the same
    average size, centred where the shape is."""
    src = np.array(corners, dtype=np.float32) * np.array([width, height], dtype=np.float32)
    tl, tr, br, bl = src
    w = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2
    h = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2
    cx, cy = src.mean(axis=0)
    dst = np.array([[cx - w / 2, cy - h / 2], [cx + w / 2, cy - h / 2],
                    [cx + w / 2, cy + h / 2], [cx - w / 2, cy + h / 2]], dtype=np.float32)
    return cv2.getPerspectiveTransform(src, dst)


def correct_view(frame: np.ndarray, view: dict | None) -> np.ndarray:
    """Return the frame as seen from straight above (unchanged when turned off)."""
    if not view or not view.get("enabled") or not valid_corners(view.get("corners")):
        return frame
    h, w = frame.shape[:2]
    return cv2.warpPerspective(frame, homography(view["corners"], w, h), (w, h),
                               flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def draw_corners(frame: np.ndarray, corners) -> np.ndarray:
    """Copy of the frame with the marked floor shape drawn on it (for the settings screen)."""
    out = frame.copy()
    h, w = out.shape[:2]
    pts = (np.array(corners, dtype=np.float32) * [w, h]).astype(int)
    thick = max(2, w // 400)
    cv2.polylines(out, [pts.reshape(-1, 1, 2)], True, (60, 255, 120), thick)
    for name, (x, y) in zip(("1", "2", "3", "4"), pts):
        cv2.circle(out, (int(x), int(y)), thick * 4, (60, 255, 120), -1)
        cv2.putText(out, name, (int(x) + thick * 5, int(y) - thick * 3),
                    cv2.FONT_HERSHEY_SIMPLEX, w / 900, (60, 255, 120), thick)
    return out
