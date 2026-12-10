"""Turn the hand labels (labels_manual/boxes.txt) into a YOLO detection dataset.

- Each labelled keyframe is copied with its boxes.
- Neighbouring frames that look almost identical (nothing was thrown in between)
  reuse the keyframe's boxes, which multiplies the data without extra labelling.
- The first frame of videos that start with an empty can is added with no boxes,
  so the model learns what "nothing here" looks like.
- Whole videos are held out for validation so the score is honest.

Usage: ../.venv/bin/python build_dataset.py
"""
import json
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
CLASSES = {"P": 0, "A": 1, "O": 2, "L": 3, "C": 4, "E": 5}
ITEM_NAMES = ["PET Plastic", "Aluminum", "Other"]
# Tell-tale features, labelled in labels_manual/features.txt. They are detected as
# their own classes and then used as evidence for the item they sit on:
# a wrap label or a cap/neck says "PET bottle", a pull-tab/domed end says "aluminum can".
FEATURE_NAMES = ["PET label", "Bottle cap", "Can end"]
NAMES = ITEM_NAMES
VAL_VIDEOS = {"IMG_0372", "IMG_0378"}
EMPTY_START = ["IMG_0366", "IMG_0367", "IMG_0368", "IMG_0369", "IMG_0370", "IMG_0372",
               "IMG_0373", "IMG_0374", "IMG_0375", "IMG_0376", "IMG_0377", "IMG_0378"]
NEIGHBOURS = 3          # frames each side to consider
SAME_SCENE_DIFF = 6.0   # mean absolute grey difference below which a frame counts as unchanged


def parse_labels(with_features=False):
    keyframes = json.loads((ROOT / "labels_manual/keyframes.json").read_text())
    labels, current = {}, None
    lines = (ROOT / "labels_manual/boxes.txt").read_text().splitlines()
    if with_features:
        lines += (ROOT / "labels_manual/features.txt").read_text().splitlines()
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("@"):
            _, video, k = line.split()
            current = keyframes[video][int(k)]
            labels.setdefault(current, [])
            continue
        c, x1, y1, x2, y2 = line.split()
        x1, y1, x2, y2 = (min(max(float(v) / 10, 0), 1) for v in (x1, y1, x2, y2))
        labels[current].append((CLASSES[c], (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))
    return labels


def small_grey(path):
    return cv2.resize(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE), (160, 160)).astype(np.float32)


def main(with_features=False):
    global NAMES
    NAMES = ITEM_NAMES + FEATURE_NAMES if with_features else ITEM_NAMES
    out = ROOT / ("dataset_feat" if with_features else "dataset")
    shutil.rmtree(out, ignore_errors=True)
    counts, images = Counter(), Counter()

    def add(frame: Path, boxes, split):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        shutil.copy(frame, out / "images" / split / frame.name)
        (out / "labels" / split / f"{frame.stem}.txt").write_text(
            "".join(f"{c} {x:.4f} {y:.4f} {w:.4f} {h:.4f}\n" for c, x, y, w, h in boxes))
        images[split] += 1
        for b in boxes:
            counts[(split, NAMES[b[0]])] += 1

    used = set()
    for rel, boxes in parse_labels(with_features).items():
        frame = ROOT / rel
        video = frame.parent.name
        split = "val" if video in VAL_VIDEOS else "train"
        frames = sorted(frame.parent.glob("*.jpg"))
        i = frames.index(frame)
        ref = small_grey(frame)
        add(frame, boxes, split)
        used.add(frame)
        if split == "train":  # keep validation to genuinely hand-labelled frames
            for j in range(max(0, i - NEIGHBOURS), min(len(frames), i + NEIGHBOURS + 1)):
                if frames[j] not in used and np.abs(small_grey(frames[j]) - ref).mean() < SAME_SCENE_DIFF:
                    add(frames[j], boxes, split)
                    used.add(frames[j])
    for video in EMPTY_START:
        first = sorted((ROOT / "frames" / video).glob("*.jpg"))[0]
        if first not in used:
            add(first, [], "val" if video in VAL_VIDEOS else "train")

    (out / "data.yaml").write_text(
        f"path: {out}\ntrain: images/train\nval: images/val\nnames:\n" +
        "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))
    print(out.name, "images:", dict(images))
    print("boxes:", {f"{s}/{n}": c for (s, n), c in sorted(counts.items())})


if __name__ == "__main__":
    main(False)   # dataset/       items only (3 classes)
    main(True)    # dataset_feat/  items + tell-tale features (6 classes)
