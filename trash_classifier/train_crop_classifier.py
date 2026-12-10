"""Second-opinion classifier: looks at one boxed item at a time, close up.

Cuts every hand-labelled item out of the keyframes (with a little margin) and
trains a small image classifier on those cut-outs. At prediction time its
opinion is blended with the detector's (see fusion.py).

Usage: ../.venv/bin/python train_crop_classifier.py [--epochs 60]
"""
import argparse
import os
import shutil
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent
from build_dataset import ITEM_NAMES, VAL_VIDEOS, parse_labels  # noqa: E402

PAD = 0.12  # margin around each box, as a share of its size


def crop(im, cx, cy, w, h, pad=PAD):
    H, W = im.shape[:2]
    x1, x2 = int((cx - w / 2 - w * pad) * W), int((cx + w / 2 + w * pad) * W)
    y1, y2 = int((cy - h / 2 - h * pad) * H), int((cy + h / 2 + h * pad) * H)
    return im[max(y1, 0):min(y2, H), max(x1, 0):min(x2, W)]


def build():
    out = ROOT / "dataset_crops"
    shutil.rmtree(out, ignore_errors=True)
    n = {}
    for rel, boxes in parse_labels().items():
        frame = ROOT / rel
        split = "val" if frame.parent.name in VAL_VIDEOS else "train"
        im = cv2.imread(str(frame))
        for i, (c, cx, cy, w, h) in enumerate(boxes):
            piece = crop(im, cx, cy, w, h)
            if min(piece.shape[:2]) < 24:
                continue
            d = out / split / ITEM_NAMES[c]
            d.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(d / f"{frame.stem}_{i}.jpg"), piece)
            n[(split, ITEM_NAMES[c])] = n.get((split, ITEM_NAMES[c]), 0) + 1
    print("crops:", {f"{s}/{k}": v for (s, k), v in sorted(n.items())})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    data = build()
    os.chdir(ROOT / "weights")
    from ultralytics import YOLO
    YOLO("yolo26s-cls.pt").train(
        data=str(data), epochs=a.epochs, imgsz=224, batch=32, device=a.device, workers=2,
        project=str(ROOT / "runs"), name="crops", exist_ok=True, patience=20, seed=0,
        degrees=30, translate=0.1, scale=0.4, fliplr=0.5, flipud=0.5,
        hsv_h=0.015, hsv_s=0.6, hsv_v=0.4, erasing=0.3,
    )
