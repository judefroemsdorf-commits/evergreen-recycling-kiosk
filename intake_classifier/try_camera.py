"""Build book page 6, step 4: hold an item up to the camera and see what the model says.

Prints one word and one percent about twice a second. Press Ctrl+C to stop.
Under the "not sure" line it prints "unsure" (start at 80%, build book page 8).

Usage: ../.venv/bin/python try_camera.py [--camera 0] [--line 0.8]
"""
import argparse
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--line", type=float, default=0.8)
    ap.add_argument("--weights", default=str(sorted((ROOT / "weights").glob("evergreen_intake_*.pt"))[-1]))
    a = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(a.weights)
    cam = cv2.VideoCapture(a.camera)
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cam.isOpened():
        raise SystemExit("The camera could not be opened. Allow camera access for the Terminal and try again.")
    while True:
        ok, frame = cam.read()
        if not ok:
            raise SystemExit("The camera stopped sending pictures.")
        probs = model.predict(frame, imgsz=224, verbose=False)[0].probs
        word, sure = model.names[probs.top1], float(probs.top1conf)
        print(f"{word if sure >= a.line else 'unsure':9s} {sure:.0%}   (best guess: {word})")
        time.sleep(0.5)
