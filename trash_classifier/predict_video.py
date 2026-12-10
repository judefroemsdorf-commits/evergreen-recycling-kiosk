"""Run the trash-can detector on a video and report which kinds of trash are in the can.

The video is cut into frames (default 2 per second); every frame is run through the
detector, which boxes each item as PET Plastic, Aluminum or Other.

Usage:
  ../.venv/bin/python predict_video.py --video path/to/video.mov
  ../.venv/bin/python predict_video.py --video clip.mov --save-video   # also write a boxed copy

Each throw into the can is also found from the movement in the video, and a second
model names its material from how the item looks in flight (turn off with --no-motion).

Output: a printed summary, plus results/<video name>.json (and .mp4 with --save-video).
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent
COLOURS = {"PET Plastic": (255, 120, 0), "Aluminum": (0, 0, 255), "Other": (0, 200, 0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--weights", default=str(ROOT / "runs/trashcan/weights/best.pt"))
    ap.add_argument("--fps", type=float, default=2.0, help="frames per second to analyse")
    ap.add_argument("--conf", type=float, default=0.35, help="minimum detection confidence")
    ap.add_argument("--min-frames", type=float, default=0.1,
                    help="a kind counts as present if seen in at least this share of frames")
    ap.add_argument("--save-video", action="store_true")
    ap.add_argument("--no-motion", action="store_true", help="skip the per-throw motion classifier")
    a = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(a.weights)
    names = model.names

    video = Path(a.video)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"Could not open {video}")

    throws = []
    if not a.no_motion:
        from motion import MOTION_WEIGHTS, classify_throws
        if MOTION_WEIGHTS.exists():
            throws = classify_throws(video, YOLO(str(MOTION_WEIGHTS)))
        else:
            print(f"(no motion classifier at {MOTION_WEIGHTS}; skipping throws)")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(src_fps / a.fps))
    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    writer = None

    frames, index = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if index % step == 0:
            r = model.predict(frame, conf=a.conf, imgsz=640, verbose=False)[0]
            dets = [{"kind": names[int(c)], "conf": round(float(s), 3),
                     "box": [round(float(v), 1) for v in b]}
                    for c, s, b in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxy)]
            frames.append({"time_s": round(index / src_fps, 2), "detections": dets})
            if a.save_video:
                for d in dets:
                    x1, y1, x2, y2 = map(int, d["box"])
                    col = COLOURS.get(d["kind"], (255, 255, 255))
                    cv2.rectangle(frame, (x1, y1), (x2, y2), col, 3)
                    cv2.putText(frame, f'{d["kind"]} {d["conf"]:.2f}', (x1 + 4, max(y1 + 26, 26)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)
                now = index / src_fps
                for k, t in enumerate(throws, 1):
                    if t["start_s"] <= now <= t["end_s"] + 1.5:
                        text = f'Throw {k}: {t["material"]} {t["conf"]:.0%}'
                        col = COLOURS.get(t["material"], (255, 255, 255))
                        cv2.putText(frame, text, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 0), 8)
                        cv2.putText(frame, text, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.6, col, 3)
                if writer is None:
                    h, w = frame.shape[:2]
                    writer = cv2.VideoWriter(str(out_dir / f"{video.stem}.mp4"),
                                             cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (w, h))
                writer.write(frame)
        index += 1
    if writer is not None:
        writer.release()
    if not frames:
        raise SystemExit("No frames could be read from the video.")

    # Summarise: how often each kind is seen, and how many items are visible at the end.
    seen = Counter()
    for f in frames:
        for kind in {d["kind"] for d in f["detections"]}:
            seen[kind] += 1
    tail = frames[-max(1, len(frames) // 10):]  # last 10% of the video = the fullest can
    kinds = list(names.values())
    summary = {}
    for kind in kinds:
        share = seen[kind] / len(frames)
        per_frame = sorted(sum(d["kind"] == kind for d in f["detections"]) for f in tail)
        summary[kind] = {
            "present": share >= a.min_frames,
            "share_of_frames": round(share, 3),
            "visible_items_at_end": per_frame[len(per_frame) // 2],
        }
    thrown = Counter(t["material"] for t in throws)
    result = {"video": str(video), "frames_analysed": len(frames), "summary": summary,
              "throws_by_material": dict(thrown), "throws": throws, "frames": frames}
    (out_dir / f"{video.stem}.json").write_text(json.dumps(result, indent=1))

    print(f"\n{video.name}: analysed {len(frames)} frames")
    for kind, s in summary.items():
        mark = "YES" if s["present"] else "no "
        print(f"  {mark}  {kind:12s} seen in {s['share_of_frames']:.0%} of frames, "
              f"~{s['visible_items_at_end']} visible at the end")
    present = [k for k, s in summary.items() if s["present"]]
    print("In the can:", ", ".join(present) if present else "nothing detected (empty)")
    if throws:
        print(f"Throws seen: {len(throws)}  (" + ", ".join(f"{n} {k}" for k, n in thrown.most_common()) + ")")
        for k, t in enumerate(throws, 1):
            print(f'  {k:2d}. {t["start_s"]:6.1f}s  {t["material"]:12s} {t["conf"]:.0%}  ({t["frames"]} frames)')
    print(f"Details: {out_dir / (video.stem + '.json')}")


if __name__ == "__main__":
    main()
