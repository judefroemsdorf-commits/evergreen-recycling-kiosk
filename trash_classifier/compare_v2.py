"""Old kiosk detector vs the one retrained with the Amazeum kiosk frames.

Scores each on the held-out frames, separately for the original bin videos and
for the kiosk camera view (confidence >= 0.35, box overlap >= 0.5).

Usage: ../.venv/bin/python compare_v2.py
"""
import json
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
MODELS = {"current kiosk model": ROOT / "runs/trashcan/weights/best.pt",
          "retrained with kiosk frames": ROOT / "runs/trashcan_v2/weights/best.pt"}
NAMES = ["PET Plastic", "Aluminum", "Other"]
CONF, IOU = 0.35, 0.5


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def score(model, images):
    tp, fp, fn = [0] * 3, [0] * 3, [0] * 3
    for img in images:
        im = cv2.imread(str(img))
        H, W = im.shape[:2]
        gts = []
        lab = ROOT / "dataset_v2/labels/val" / (img.stem + ".txt")
        for line in lab.read_text().splitlines() if lab.exists() else []:
            c, x, y, w, h = map(float, line.split())
            gts.append((int(c), [(x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H]))
        r = model.predict(im, conf=CONF, imgsz=640, verbose=False)[0]
        preds = [(int(c), b.tolist()) for c, b in zip(r.boxes.cls, r.boxes.xyxy)]
        pairs = sorted(((iou(g[1], p[1]), gi, pi) for gi, g in enumerate(gts)
                        for pi, p in enumerate(preds) if g[0] == p[0]), reverse=True)
        ug, up = set(), set()
        for v, gi, pi in pairs:
            if v < IOU:
                break
            if gi in ug or pi in up:
                continue
            ug.add(gi); up.add(pi); tp[gts[gi][0]] += 1
        for gi, g in enumerate(gts):
            fn[g[0]] += gi not in ug
        for pi, p in enumerate(preds):
            fp[p[0]] += pi not in up
    out = {}
    for c, name in enumerate(NAMES):
        p = tp[c] / (tp[c] + fp[c]) if tp[c] + fp[c] else 0.0
        r = tp[c] / (tp[c] + fn[c]) if tp[c] + fn[c] else 0.0
        out[name] = {"found": tp[c], "missed": fn[c], "false_alarms": fp[c],
                     "precision": round(p, 3), "recall": round(r, 3),
                     "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0}
    T, F, N = sum(tp), sum(fp), sum(fn)
    out["all"] = {"found": T, "missed": N, "false_alarms": F,
                  "precision": round(T / (T + F), 3) if T + F else 0.0, "recall": round(T / (T + N), 3) if T + N else 0.0}
    return out


def main():
    val = sorted((ROOT / "dataset_v2/images/val").glob("*.jpg"))
    sets = {"bin videos (12 frames)": [f for f in val if f.name.startswith("IMG_")],
            "kiosk camera (10 frames)": [f for f in val if f.name.startswith("Amazeum_")]}
    results = {}
    for label, path in MODELS.items():
        if not path.exists():
            continue
        model = YOLO(str(path))
        results[label] = {s: score(model, imgs) for s, imgs in sets.items()}
        for s in sets:
            a = results[label][s]["all"]
            print(f"{label:28s} | {s:24s} | found {a['found']:3d}  missed {a['missed']:3d}  false alarms {a['false_alarms']:3d}"
                  f"  precision {a['precision']:.2f}  recall {a['recall']:.2f}")
            for n in NAMES:
                c = results[label][s][n]
                print(f"{'':28s} |   {n:22s} | found {c['found']:3d}  missed {c['missed']:3d}  false alarms {c['false_alarms']:3d}")
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/comparison_v2.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
