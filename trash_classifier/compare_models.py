"""Honest comparison of the old and new pipelines on the held-out videos.

Part 1 (hand-labelled validation frames): per-material precision / recall / F1.
Part 2 (frame groups): the same, after voting over groups of N neighbouring frames
        centred on each labelled frame (items don't move between throws).
Usage: ../.venv/bin/python compare_models.py
"""
import json
from pathlib import Path

import cv2
from ultralytics import YOLO

from build_dataset import ITEM_NAMES, VAL_VIDEOS, parse_labels
from fusion import fuse, iou, raw_detect, vote_across_frames

ROOT = Path(__file__).resolve().parent
CONF = 0.35


def score(preds, gts, tally):
    """Greedy match by IoU>=0.5; a match with the wrong material is a miss + a false alarm."""
    used = set()
    for p in sorted(preds, key=lambda d: -d["det_conf"]):
        best, bi = 0.5, None
        for gi, g in enumerate(gts):
            if gi not in used and iou(p["box"], g["box"]) >= best:
                best, bi = iou(p["box"], g["box"]), gi
        if bi is not None:
            used.add(bi)
            tally["matched"] += 1
            if gts[bi]["name"] == p["name"]:
                tally[p["name"]]["tp"] += 1
                tally["right"] += 1
                continue
            tally[gts[bi]["name"]]["fn"] += 1
        tally[p["name"]]["fp"] += 1
    for gi, g in enumerate(gts):
        if gi not in used:
            tally[g["name"]]["fn"] += 1


def new_tally():
    t = {n: {"tp": 0, "fp": 0, "fn": 0} for n in ITEM_NAMES}
    t.update(matched=0, right=0)
    return t


def report(name, t):
    f1s, cells = [], []
    for n in ITEM_NAMES:
        tp, fp, fn = t[n]["tp"], t[n]["fp"], t[n]["fn"]
        p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        f1 = 2 * p * r / max(p + r, 1e-9)
        f1s.append(f1)
        cells.append(f"{n[:3]} P{p:.2f} R{r:.2f} F{f1:.2f}")
    acc = t["right"] / max(t["matched"], 1)
    print(f"{name:34s} macroF1 {sum(f1s)/3:.3f} | material right on found items {acc:.2f} ({t['right']}/{t['matched']}) | " + " | ".join(cells))
    return {"macro_f1": sum(f1s) / 3, "material_acc": acc}


def main():
    old = YOLO(str(ROOT / "runs/trashcan/weights/best.pt"))
    new = YOLO(str(ROOT / "runs/trashcan_feat/weights/best.pt"))
    cp = ROOT / "runs/crops/weights/best.pt"
    crop = YOLO(str(cp)) if cp.exists() else None
    val = {rel: boxes for rel, boxes in parse_labels().items() if Path(rel).parent.name in VAL_VIDEOS}

    variants = {
        "old detector": lambda im: fuse(raw_detect(old, im)[0], [], use_features=False),
        "new detector (raw)": lambda im: fuse(raw_detect(new, im)[0], [], use_features=False),
        "new + feature votes": lambda im: fuse(*raw_detect(new, im)),
        "old + close-up classifier": lambda im: fuse(raw_detect(old, im)[0], [], im, crop, use_features=False),
        "new + features + close-up": lambda im: fuse(*raw_detect(new, im), im, crop),
    }
    if crop is None:
        variants = {k: v for k, v in variants.items() if "close-up" not in k}
    results = {}
    for group in (1, 3, 5, 9):
        print(f"\n=== frames per decision: {group} ===")
        for name, fn in variants.items():
            t = new_tally()
            for rel, boxes in val.items():
                frame = ROOT / rel
                frames = sorted(frame.parent.glob("*.jpg"))
                i = frames.index(frame)
                im0 = cv2.imread(str(frame))
                H, W = im0.shape[:2]
                gts = [{"name": ITEM_NAMES[c], "box": [(x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H]}
                       for c, x, y, w, h in boxes]
                if group == 1:
                    preds = [p for p in fn(im0) if p["det_conf"] >= CONF]
                else:
                    half = group // 2
                    idx = range(max(0, i - half), min(len(frames), i + half + 1))
                    per = [[p for p in fn(cv2.imread(str(frames[j]))) if p["det_conf"] >= CONF * 0.7] for j in idx]
                    preds = vote_across_frames(per)
                    preds = [p for p in preds if p["det_conf"] >= CONF * 0.85]
                score(preds, gts, t)
            results[f"{name} x{group}"] = report(name, t)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/comparison.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
