from __future__ import annotations
from pathlib import Path
import shutil
import cv2
import numpy as np

from .constants import FRAMES_DIR, EARLY_FRAMES_DIR, MIDDLE_FRAMES_DIR, LATE_FRAMES_DIR, ensure_dirs
from .database import save_frames, update_sample_status


def _blur_score(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _motion_score(prev_gray, gray) -> float:
    if prev_gray is None:
        return 0.0
    diff = cv2.absdiff(prev_gray, gray)
    return float(diff.mean())


def _category(i: int, total: int) -> str:
    if total <= 0:
        return "middle"
    ratio = i / max(1, total - 1)
    if ratio < 0.25:
        return "early"
    if ratio < 0.70:
        return "middle"
    return "late"


def _bucket_dir(category: str) -> Path:
    return {"early": EARLY_FRAMES_DIR, "middle": MIDDLE_FRAMES_DIR, "late": LATE_FRAMES_DIR}.get(category, MIDDLE_FRAMES_DIR)


def extract_frames(sample_id: str, video_path: str | Path, max_frames: int = 80, every_n: int | None = None) -> list[dict]:
    """Extract frames from a falling-object video and persist metadata immediately.

    Saves every extracted frame under frames/<sample_id>/ and also copies it into early/middle/late folders.
    This function is safe to rerun; frame IDs are deterministic by sample_id and frame number.
    """
    ensure_dirs()
    video_path = Path(video_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if every_n is None:
        every_n = max(1, total // max_frames) if total > max_frames else 1

    sample_frame_dir = FRAMES_DIR / sample_id
    sample_frame_dir.mkdir(parents=True, exist_ok=True)
    records = []
    prev_gray = None
    i = 0
    saved_i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % every_n != 0:
            i += 1
            continue
        category = _category(i, total)
        frame_id = f"{sample_id}_f{i:05d}"
        frame_path = sample_frame_dir / f"{frame_id}.jpg"
        cv2.imwrite(str(frame_path), frame)
        bucket = _bucket_dir(category) / f"{frame_id}.jpg"
        shutil.copy2(frame_path, bucket)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = _blur_score(gray)
        motion = _motion_score(prev_gray, gray)
        prev_gray = gray
        records.append({
            "frame_id": frame_id, "sample_id": sample_id, "frame_number": i,
            "time_sec": i / fps if fps else 0, "category": category,
            "file_path": str(frame_path), "bucket_path": str(bucket),
            "blur_score": blur, "motion_score": motion,
            "is_selected": int(category in ("early", "late") and blur > 30),
            "is_rejected": 0, "is_blurry_keep": int(category == "middle" and blur <= 30),
            "is_side_facing": 1,
        })
        saved_i += 1
        if saved_i >= max_frames:
            break
        i += 1
    cap.release()
    save_frames(records)
    update_sample_status(sample_id, "frames_extracted", frame_count=len(records))
    return records
