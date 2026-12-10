#!/usr/bin/env python3
"""Check installation, shipped assets, database integrity, and optional inference."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Hash every supplied asset (~2.53 GB).")
    parser.add_argument("--inference", action="store_true", help="Run the trash-can detector on one included raw frame.")
    args = parser.parse_args()
    failures = []
    def check(label, condition, detail=""):
        print(f"{'PASS' if condition else 'FAIL'} {label}" + (f": {detail}" if detail else ""))
        if not condition:
            failures.append(label)
    check("Python version", (3,11) <= sys.version_info[:2] <= (3,12), sys.version.split()[0])
    for name in ["streamlit", "cv2", "numpy", "pandas", "torch", "torchvision", "ultralytics", "yaml", "sklearn"]:
        try:
            module = importlib.import_module(name)
            check(name, True, str(getattr(module,"__version__","available")))
        except Exception as exc:
            check(name, False, str(exc))
    assets = json.loads((ROOT / "data/asset-manifest.json").read_text())["files"]
    # The working databases change during normal collection/import. Check their
    # SQLite integrity below, while hashes protect the immutable source assets.
    selected = [f for f in assets if not f["path"].endswith(".db")] if args.full else [f for f in assets if f["path"].startswith("event_kiosk/models/")]
    errors = []
    for entry in selected:
        path = ROOT / entry["path"]
        if not path.is_file() or sha256(path) != entry["sha256"]:
            errors.append(entry["path"])
    check("Asset checksums", not errors, f"{len(selected)} checked; mismatches: {errors[:5]}")
    for rel in ["event_kiosk/event_dataset.db", "yolo_pipeline/projects/evergreen_v1/evergreen.db"]:
        path = ROOT / rel
        try:
            with sqlite3.connect(path.as_uri()+"?mode=ro&immutable=1", uri=True) as con:
                check(rel, con.execute("PRAGMA integrity_check").fetchone()[0] == "ok")
        except Exception as exc:
            check(rel, False, str(exc))
    state = json.loads((ROOT / "data/source-state.json").read_text())
    print("INFO Historical data gaps retained:", json.dumps(state["historical_data_gaps"]))
    if args.inference and not failures:
        sys.path.insert(0, str(ROOT / "scripts"))
        from predict import predict
        raw = sorted((ROOT / "event_kiosk/event_frames").glob("*/raw/*.jpg"))
        if raw:
            result = predict(raw[len(raw)//2])
            check("Trash-can detector inference", len(result["predictions"]) >= 1, str(result["in_the_can"]))
        else:
            check("Trash-can detector inference", False, "No raw frames found; run git lfs pull")
    if failures:
        print("Restore missing assets with git lfs pull; install dependencies with scripts/setup.sh.")
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())
