"""Build book pages 7 and 8: give the model the TEST photos and pick the "not sure" line.

Shows every TEST photo to the model, fills in the page 7 table (what it really
was against what the model said), and shows how many answers would be sent or
held back at each "not sure" line. Results go to results/.

Usage: ../.venv/bin/python test.py [weights/evergreen_intake_YYYY-MM-DD.pt]
"""
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LINES = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]


def group(name):
    return name[:12] if name.startswith("bin_") else name.rsplit("_", 1)[0]


def main(weights):
    from ultralytics import YOLO
    model = YOLO(str(weights))
    said_names = list(model.names.values())
    rows = []
    for folder in sorted((ROOT / "photos" / "TEST").iterdir()):
        files = sorted(folder.glob("*.jpg"))
        for i in range(0, len(files), 64):
            for f, res in zip(files[i:i + 64], model.predict(files[i:i + 64], imgsz=224, verbose=False)):
                rows.append({"photo": f.name, "item": group(f.name), "really": folder.name,
                             "said": model.names[res.probs.top1], "sure": round(float(res.probs.top1conf), 3)})
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    with open(out / f"test_{weights.stem}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    real_names = sorted({r["really"] for r in rows})
    table = Counter((r["really"], r["said"]) for r in rows)
    print("\nEvery TEST photo (rows: what it really was, columns: what the model said)")
    print(f"{'':10s}" + "".join(f"{s:>10s}" for s in said_names))
    for a in real_names:
        print(f"{a:10s}" + "".join(f"{table[(a, s)]:>10d}" for s in said_names))
    right = sum(r["really"] == r["said"] for r in rows)
    print(f"right: {right} of {len(rows)} photos ({right / len(rows):.0%})")

    items = defaultdict(list)
    for r in rows:
        items[(r["really"], r["item"])].append(r)
    print("\nBy item (a clip or a bin video): photos right / photos")
    for (really, item), rs in sorted(items.items()):
        print(f"  {really:9s} {item:16s} {sum(r['said'] == really for r in rs):>3d} / {len(rs):<3d} "
              f"said: {dict(Counter(r['said'] for r in rs))}")

    print("\nThe 'not sure' line (sent = the machine would move)")
    print(f"{'line':>6s}{'sent right':>12s}{'sent wrong':>12s}{'held back':>11s}")
    for line in LINES:
        sent = [r for r in rows if r["sure"] >= line]
        ok = sum(r["really"] == r["said"] for r in sent)
        print(f"{line:>6.0%}{ok:>12d}{len(sent) - ok:>12d}{len(rows) - len(sent):>11d}")
    return rows, real_names, said_names, table


if __name__ == "__main__":
    w = Path(sys.argv[1]) if len(sys.argv) > 1 else sorted((ROOT / "weights").glob("evergreen_intake_*.pt"))[-1]
    main(w.resolve())
