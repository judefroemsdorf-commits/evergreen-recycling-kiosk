#!/usr/bin/env python3
"""Run the kiosk's trash-can detector on an image or video without a camera."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "event_kiosk"))


def predict(path: Path, video: bool = False, keyframes: int = 8) -> dict:
    import cv2
    from event_kiosk import can_label, compute_review_flag, run_trash_inference, summarize_can
    if keyframes < 1:
        raise ValueError("keyframes must be positive")
    if not path.is_file():
        raise ValueError(f"Input file does not exist: {path}")
    if video:
        cap = cv2.VideoCapture(str(path))
        try:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if not cap.isOpened() or total < 1:
                raise ValueError(f"Cannot read video: {path}")
            n = min(keyframes, total)
            positions = sorted({round(i*(total-1)/max(1,n-1)) for i in range(n)})
            frames = []
            for pos in positions:
                cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f"Cannot decode frame {pos}: {path}")
                frames.append(frame)
        finally:
            cap.release()
    else:
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Cannot decode image: {path}")
        frames = [image]
        positions = [0]
    per_frame, rows = run_trash_inference(frames, list(range(len(frames))), 0)
    for row in rows:
        row["frame_index"] = positions[row["frame_index"]]
    detections = [r["detections"] for r in per_frame]
    summary = summarize_can(detections)
    confidence, rate, review, reason = compute_review_flag(detections)
    return {"input": str(path), "keyframes": len(frames), "in_the_can": can_label(summary),
            "summary": summary, "mean_detection_confidence": confidence, "detection_rate": rate,
            "needs_review": review, "review_reason": reason, "predictions": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", type=Path)
    group.add_argument("--video", type=Path)
    parser.add_argument("--keyframes", type=int, default=8)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        result = predict(args.image or args.video, bool(args.video), args.keyframes)
        content = json.dumps(result, indent=2)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(content+"\n")
        print(content)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Prediction failed: {exc}\n")


if __name__ == "__main__":
    main()
