"""Train the trash-can detector (YOLO26s, same family as the kiosk models).

Finds every item in a frame and labels it PET Plastic, Aluminum or Other.
Augmentation (random rotation, crop/zoom, shift, flips, colour changes, mosaic)
is applied fresh every epoch to reduce overfitting to the 13 source videos.

Usage: ../.venv/bin/python train.py [--epochs 80]
"""
import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT / "weights")  # pretrained weights download here

from ultralytics import YOLO  # noqa: E402
import torch  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--model", default="yolo26s.pt")
    ap.add_argument("--data", default="dataset", help="dataset folder (dataset or dataset_feat)")
    ap.add_argument("--name", default="trashcan", help="run name under runs/")
    ap.add_argument("--perspective", type=float, default=0.0,
                    help="random camera-tilt warp (0 to 0.001); use ~0.0005 for an angled camera")
    ap.add_argument("--resume", action="store_true", help="continue an interrupted run of this name")
    a = ap.parse_args()
    device = "mps" if torch.backends.mps.is_available() else ("0" if torch.cuda.is_available() else "cpu")
    last = ROOT / "runs" / a.name / "weights/last.pt"
    if a.resume and last.exists():
        YOLO(str(last)).train(resume=True)
        raise SystemExit
    YOLO(a.model).train(
        data=str(ROOT / a.data / "data.yaml"), epochs=a.epochs, imgsz=a.imgsz, batch=16,
        device=device, workers=4, project=str(ROOT / "runs"), name=a.name, exist_ok=True,
        patience=25, seed=0,
        # augmentation
        degrees=30, translate=0.1, scale=0.5, shear=2, perspective=a.perspective, fliplr=0.5, flipud=0.5,
        hsv_h=0.015, hsv_s=0.6, hsv_v=0.4, mosaic=1.0, close_mosaic=10,
    )
