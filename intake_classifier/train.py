"""Build book page 6: train a YOLO classify model from the photo folders.

Splits photos/ into train and val so that photos from the same clip (or the same
bin video) stay together, then trains yolo11n-cls. TEST is never touched here.
A folder with no photos (empty, for now) is left out.

Usage: ../.venv/bin/python train.py [--epochs 40]
"""
import argparse
import datetime
import random
import shutil
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CLASSES = ["PET", "aluminum", "trash", "empty"]
VAL_SHARE = 0.15


def group(name):
    """pet_0050_03.jpg -> pet_0050 (the clip); bin_IMG_0366_01050_0.jpg -> bin_IMG_0366 (the video)."""
    return name[:12] if name.startswith("bin_") else name.rsplit("_", 1)[0]


def split():
    data = ROOT / "dataset"
    shutil.rmtree(data, ignore_errors=True)
    rng = random.Random(0)
    counts = {}
    for c in CLASSES:
        groups = defaultdict(list)
        for p in sorted((ROOT / "photos" / c).glob("*.jpg")):
            groups[group(p.name)].append(p)
        if not groups:
            continue
        # clips and bin videos are split separately, so val gets some of each
        val = set()
        for kind in (True, False):
            names = sorted(g for g in groups if g.startswith("bin_") == kind)
            rng.shuffle(names)
            val.update(names[:max(1, round(len(names) * VAL_SHARE))] if len(names) > 1 else [])
        files = {"train": [p for g in groups if g not in val for p in groups[g]],
                 "val": [p for g in val for p in groups[g]]}
        for part, ps in files.items():
            (data / part / c).mkdir(parents=True)
            for p in ps:
                shutil.copy(p, data / part / c / p.name)
        counts[c] = {k: len(v) for k, v in files.items()}
    # every class gets about as many training photos as the biggest one
    most = max(v["train"] for v in counts.values())
    for c, v in counts.items():
        ps = sorted((data / "train" / c).glob("*.jpg"))
        for i in range(most - len(ps)):
            p = ps[i % len(ps)]
            shutil.copy(p, p.with_name(f"{p.stem}_copy{i // len(ps) + 1}.jpg"))
    print("photos (train/val):", counts)
    return data


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()
    data = split()
    from ultralytics import YOLO
    (ROOT / "weights").mkdir(exist_ok=True)
    model = YOLO(str(ROOT / "weights" / "yolo11n-cls.pt"))
    model.train(data=str(data), epochs=a.epochs, imgsz=224, batch=32, device=a.device, workers=2,
                project=str(ROOT / "runs"), name="intake", exist_ok=True, patience=15, seed=0,
                degrees=20, translate=0.1, scale=0.4, fliplr=0.5, flipud=0.5, hsv_v=0.4, erasing=0.2)
    best = ROOT / "runs" / "intake" / "weights" / "best.pt"
    dated = ROOT / "weights" / f"evergreen_intake_{datetime.date.today():%Y-%m-%d}.pt"
    shutil.copy(best, dated)
    print("saved", dated)
