"""How well does the motion classifier do on held-out throws, one frame at a
time versus groups of 3 / 5 / 10 consecutive frames versus the whole throw?

Usage: ../.venv/bin/python eval_motion.py
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent


def main():
    model = YOLO(str(ROOT / "runs/motion/weights/best.pt"))
    throws = defaultdict(list)  # (class, video_throw) -> [probs per frame]
    names = None
    for d in sorted((ROOT / "dataset_motion/val").iterdir()):
        files = sorted(d.glob("*.jpg"))
        for i in range(0, len(files), 32):
            for f, r in zip(files[i:i + 32], model.predict([str(x) for x in files[i:i + 32]], imgsz=224, verbose=False)):
                names = r.names
                throws[(d.name, f.stem.rsplit("_", 1)[0])].append(r.probs.data.cpu().numpy())
    idx = {v: k for k, v in names.items()}
    out = {}
    for g in (1, 3, 5, 10, 0):
        right = total = 0
        per = defaultdict(lambda: [0, 0])
        for (cls, _), ps in throws.items():
            ps = np.array(ps)
            groups = [ps] if g == 0 else [ps[i:i + g] for i in range(0, max(1, len(ps) - g + 1))]
            for grp in groups:
                ok = int(grp.mean(axis=0).argmax() == idx[cls])
                right += ok; total += 1
                per[cls][0] += ok; per[cls][1] += 1
        label = "whole throw" if g == 0 else f"{g} frame(s)"
        bal = float(np.mean([a / b for a, b in per.values()]))
        out[label] = {"accuracy": right / total, "balanced_accuracy": bal, "decisions": total,
                      "per_class": {k: f"{a}/{b}" for k, (a, b) in per.items()}}
        print(f"{label:12s} accuracy {right/total:.3f}  balanced {bal:.3f}  ({right}/{total})  {dict(out[label]['per_class'])}")
    print("held-out throws:", len(throws))
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/motion_eval.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
