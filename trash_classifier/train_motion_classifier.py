"""Train the motion classifier on the in-flight cut-outs (see build_motion_dataset.py).

Usage: ../.venv/bin/python train_motion_classifier.py [--epochs 40]
"""
import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    os.chdir(ROOT / "weights")
    from ultralytics import YOLO
    YOLO("yolo26s-cls.pt").train(
        data=str(ROOT / "dataset_motion"), epochs=a.epochs, imgsz=224, batch=32, device=a.device, workers=2,
        project=str(ROOT / "runs"), name="motion", exist_ok=True, patience=12, seed=0,
        degrees=30, translate=0.1, scale=0.4, fliplr=0.5, flipud=0.5,
        hsv_h=0.015, hsv_s=0.6, hsv_v=0.4, erasing=0.3,
    )
