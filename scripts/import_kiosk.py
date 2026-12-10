#!/usr/bin/env python3
"""Register the included training captures in the annotation dashboard."""
from pathlib import Path
import argparse
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "event_kiosk/event_frames")
    parser.add_argument("--frames-per-session", type=int, default=12)
    parser.add_argument("--project-dir", type=Path)
    args = parser.parse_args()
    if args.project_dir:
        os.environ["EVERGREEN_PROJECT_DIR"] = str(args.project_dir.resolve())
    sys.path.insert(0, str(ROOT / "yolo_pipeline"))
    from evergreen.kiosk_importer import import_kiosk_sessions
    try:
        print(json.dumps(import_kiosk_sessions(args.source, args.frames_per_session), indent=2))
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        parser.exit(1, f"Import failed: {exc}\n")


if __name__ == "__main__":
    main()
