"""Run the EverGreen trash-can detector on a Raspberry Pi 5 with a USB camera.

It boxes every item the camera sees as PET Plastic, Aluminum or Other and prints
a running count. On first run it converts the model to NCNN, the format that
runs fastest on the Pi's own processor.

Usage (on the Pi, inside the virtual environment):
  python pi/detect_pi.py                 # Logitech / USB camera, with a preview window
  python pi/detect_pi.py --no-show       # no screen attached: just print what it sees
  python pi/detect_pi.py --source clip.mp4 --save out.mp4   # test on a video file

This uses the Pi's CPU. The AI HAT is not used by this script; see pi/README.md.
"""
import argparse
import time
from collections import Counter
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = ROOT / "event_kiosk/models/evergreen_trashcan.pt"
COLOURS = {"PET Plastic": (255, 140, 30), "Aluminum": (60, 60, 255), "Other": (80, 210, 60)}


def load_model(weights: Path, imgsz: int, use_ncnn: bool):
    from ultralytics import YOLO
    if not use_ncnn:
        return YOLO(str(weights))
    ncnn_dir = weights.with_name(f"{weights.stem}_{imgsz}_ncnn_model")
    if not ncnn_dir.exists():
        print(f"First run: converting the model to NCNN at {imgsz}px (takes a minute or two)...")
        exported = Path(YOLO(str(weights)).export(format="ncnn", imgsz=imgsz))
        exported.rename(ncnn_dir)
    return YOLO(str(ncnn_dir), task="detect")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="camera number (0 = first USB camera) or a video file")
    ap.add_argument("--weights", default=str(WEIGHTS))
    ap.add_argument("--imgsz", type=int, default=416, help="smaller is faster; 640 is most accurate")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--no-ncnn", action="store_true", help="run the .pt file directly (slower on a Pi)")
    ap.add_argument("--no-show", action="store_true", help="do not open a preview window")
    ap.add_argument("--save", help="write the boxed video to this file")
    a = ap.parse_args()

    model = load_model(Path(a.weights), a.imgsz, not a.no_ncnn)
    is_camera = a.source.isdigit()
    cap = cv2.VideoCapture(int(a.source), cv2.CAP_V4L2) if is_camera else cv2.VideoCapture(a.source)
    if is_camera and not cap.isOpened():
        cap = cv2.VideoCapture(int(a.source))
    if not cap.isOpened():
        raise SystemExit(f"Could not open {a.source}. For a USB camera, check it with: v4l2-ctl --list-devices")
    if is_camera:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))   # Logitech cameras are much faster in MJPG
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)                              # always work on the newest frame

    writer, last_print, fps, n = None, 0.0, 0.0, 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t0 = time.time()
            r = model.predict(frame, imgsz=a.imgsz, conf=a.conf, verbose=False)[0]
            dt = time.time() - t0
            fps = 1 / dt if fps == 0 else 0.9 * fps + 0.1 / dt
            n += 1
            counts = Counter()
            for cls, score, box in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist()):
                kind = r.names[int(cls)]
                counts[kind] += 1
                x1, y1, x2, y2 = map(int, box)
                colour = COLOURS.get(kind, (255, 255, 255))
                cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 3)
                cv2.putText(frame, f"{kind} {score:.0%}", (x1 + 4, max(y1 + 24, 24)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)
            seen = ", ".join(f"{k} x{v}" for k, v in counts.items()) or "nothing"
            cv2.putText(frame, f"{fps:.1f} fps", (10, frame.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            if time.time() - last_print > 1:
                print(f"seeing: {seen}   ({fps:.1f} frames per second)")
                last_print = time.time()
            if a.save:
                if writer is None:
                    h, w = frame.shape[:2]
                    writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"), 10, (w, h))
                writer.write(frame)
            if not a.no_show:
                cv2.imshow("EverGreen detector (press q to quit)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
    print(f"Stopped after {n} frames.")


if __name__ == "__main__":
    main()
