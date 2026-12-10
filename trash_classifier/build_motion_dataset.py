"""Cut the *moving* item out of every frame of each labelled throw.

throws/throws.csv says when each throw happened and what material it was.
For throws with a single material, every frame of the throw is compared with
the still picture just before it; the part that changed is the item in flight
(motion blur and all). Those cut-outs train the motion classifier, which is
later asked about one frame at a time and about groups of 3-10 frames.

Usage: ../.venv/bin/python build_motion_dataset.py
"""
import csv
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
from build_dataset import VAL_VIDEOS  # noqa: E402

NAMES = {"PET": "PET Plastic", "Aluminum": "Aluminum", "Other": "Other"}
FPS = 10  # frames sampled per second of throw


def moving_box(frame, before):
    """Bounding box (x1,y1,x2,y2) of the biggest region that differs from `before`, or None."""
    a = cv2.GaussianBlur(cv2.resize(frame, (320, 320)), (5, 5), 0).astype(np.int16)
    b = cv2.GaussianBlur(cv2.resize(before, (320, 320)), (5, 5), 0).astype(np.int16)
    mask = (np.abs(a - b).max(axis=2) > 28).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.dilate(mask, np.ones((15, 15), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, area = stats[i]
    if not 0.01 < area / 320 ** 2 < 0.75:
        return None
    H, W = frame.shape[:2]
    return int(x / 320 * W), int(y / 320 * H), int((x + w) / 320 * W), int((y + h) / 320 * H)


def throw_crops(cap, fps, start, end):
    """Yield (time, crop) for every usable frame of a throw."""
    def grab(t):
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(t * fps)))
        ok, fr = cap.read()
        return fr if ok else None
    before = grab(start - 0.4)
    if before is None:
        return
    for t in np.arange(start, end + 1e-6, 1 / FPS):
        fr = grab(t)
        if fr is None:
            continue
        box = moving_box(fr, before)
        if box is None:
            continue
        x1, y1, x2, y2 = box
        crop = fr[y1:y2, x1:x2]
        if min(crop.shape[:2]) >= 40:
            yield float(t), crop


def main():
    out = ROOT / "dataset_motion"
    shutil.rmtree(out, ignore_errors=True)
    n = Counter()
    for video, k, start, end, material in list(csv.reader(open(ROOT / "throws/throws.csv")))[1:]:
        if material not in NAMES:
            continue
        split = "val" if video in VAL_VIDEOS else "train"
        d = out / split / NAMES[material]
        d.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(ROOT / "videos/mixed" / f"{video}.mov"))
        fps = cap.get(cv2.CAP_PROP_FPS)
        for i, (t, crop) in enumerate(throw_crops(cap, fps, float(start), float(end))):
            s = 320 / max(crop.shape[:2])
            cv2.imwrite(str(d / f"{video}_t{int(k):02d}_{i:02d}.jpg"), cv2.resize(crop, None, fx=s, fy=s))
            n[(split, NAMES[material])] += 1
    print("motion crops:", {f"{s}/{k}": v for (s, k), v in sorted(n.items())})


if __name__ == "__main__":
    main()
