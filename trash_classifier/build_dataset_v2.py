"""Build dataset_v2/ = the original bin-video dataset + the Amazeum kiosk frames.

The Amazeum clips (EverGreen_Amazeum_Training_Videos_and_Labels) were filmed by
the kiosk camera looking into the foil-lined box. One or two frames per clip are
in frames_amazeum/ and their hand-checked boxes in labels_manual/amazeum.txt.
The kiosk frames are few, so each training one is added REPEAT times.

Run build_dataset.py first, then: ../.venv/bin/python build_dataset_v2.py
"""
import shutil
from collections import Counter
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent
CLS = {"P": 0, "A": 1, "O": 2}
VAL_CLIPS = {"Amazeum_012", "Amazeum_017", "Amazeum_022", "Amazeum_027", "Amazeum_031",
             "Amazeum_037", "Amazeum_039"}
REPEAT = 3


def read_labels():
    frames, cur = {}, None
    for line in (ROOT / "labels_manual/amazeum.txt").read_text().splitlines():
        p = line.split()
        if not p or p[0] == "#":
            continue
        if p[0] == "@":
            cur = frames.setdefault(p[1], [])
        else:
            cur.append((CLS[p[0]], *map(float, p[1:])))
    return frames


def main():
    out = ROOT / "dataset_v2"
    shutil.rmtree(out, ignore_errors=True)
    shutil.copytree(ROOT / "dataset", out, ignore=shutil.ignore_patterns("*.cache", "data.yaml"))
    n = Counter()
    for name, boxes in read_labels().items():
        img = ROOT / "frames_amazeum" / f"{name}.jpg"
        h, w = cv2.imread(str(img)).shape[:2]
        text = "".join(f"{c} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}\n"
                       for c, x1, y1, x2, y2 in boxes)
        split = "val" if name.rsplit("_", 1)[0] in VAL_CLIPS else "train"
        for k in range(REPEAT if split == "train" else 1):
            stem = f"{name}_r{k}" if split == "train" else name
            shutil.copy(img, out / "images" / split / f"{stem}.jpg")
            (out / "labels" / split / f"{stem}.txt").write_text(text)
        n[split] += 1
    (out / "data.yaml").write_text(
        f"path: {out}\ntrain: images/train\nval: images/val\nnames:\n  0: PET Plastic\n  1: Aluminum\n  2: Other\n")
    print("kiosk frames added:", dict(n), "| totals:",
          {s: len(list((out / "images" / s).glob("*.jpg"))) for s in ("train", "val")})


if __name__ == "__main__":
    main()
