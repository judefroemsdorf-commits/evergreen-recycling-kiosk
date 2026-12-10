"""Cut every video in videos/ into frames (default: 2 per second), skipping blurry ones.

Usage: ../.venv/bin/python extract_frames.py [--fps 2] [--max-side 1280]
Output: frames/<video_name>/<video_name>_<frame index>.jpg
"""
import argparse
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent
VIDEO_EXTS = {".mov", ".mp4", ".m4v", ".avi"}


def sharpness(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(cv2.resize(gray, (320, 320)), cv2.CV_64F).var()


def extract(video: Path, out_dir: Path, fps: float, max_side: int, min_sharp: float):
    cap = cv2.VideoCapture(str(video))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(src_fps / fps))
    out_dir.mkdir(parents=True, exist_ok=True)
    kept = skipped = index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if index % step == 0:
            if sharpness(frame) < min_sharp:
                skipped += 1  # item mid-throw or camera bumped
            else:
                h, w = frame.shape[:2]
                scale = max_side / max(h, w)
                if scale < 1:
                    frame = cv2.resize(frame, (round(w * scale), round(h * scale)))
                cv2.imwrite(str(out_dir / f"{video.stem}_{index:05d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                kept += 1
        index += 1
    return kept, skipped


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default=str(ROOT / "videos"))
    ap.add_argument("--out", default=str(ROOT / "frames"))
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--max-side", type=int, default=1280)
    ap.add_argument("--min-sharpness", type=float, default=15.0)
    a = ap.parse_args()
    for v in sorted(Path(a.videos).rglob("*")):
        if v.suffix.lower() in VIDEO_EXTS:
            k, s = extract(v, Path(a.out) / v.stem, a.fps, a.max_side, a.min_sharpness)
            print(f"{v.name}: kept {k} frames, skipped {s} blurry")
