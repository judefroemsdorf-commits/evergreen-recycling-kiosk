"""Import collected kiosk sessions for human review; never invent annotations."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2

from .database import (create_sample, get_sample, get_frame, init_db,
                       save_frame, save_kid_answer, update_sample_status, update_frame)


def import_kiosk_sessions(source: Path, frames_per_session: int = 12) -> dict:
    source = Path(source).resolve()
    if not source.is_dir():
        raise ValueError(f"Kiosk frame directory does not exist: {source}")
    if frames_per_session < 1:
        raise ValueError("frames_per_session must be positive")
    init_db()
    imported = skipped = frames_added = 0
    for folder in sorted(source.iterdir()):
        info_path = folder / "info.json"
        if not folder.is_dir() or not info_path.is_file():
            continue
        info = json.loads(info_path.read_text())
        raw = sorted((folder / "raw").glob("*.jpg"))
        if not raw:
            skipped += 1
            continue
        identity = info.get("session_id") or hashlib.sha256(folder.name.encode()).hexdigest()[:16]
        sid = f"kiosk_{identity}"
        existing = get_sample(sid)
        video = folder / "throw.mp4"
        create_sample(sid, str(video) if video.exists() else "", "admin_review_pending")
        update_sample_status(sid, existing["status"] if existing else "admin_review_pending",
                             str(video) if video.exists() else "", len(raw))
        if not existing:
            material = info.get("item_type", "Not sure")
            guess = {"PET Bottle": "PET_bottle", "Aluminum Can": "aluminum_can"}.get(material, "trash_unknown")
            save_kid_answer(sid, material, "Not sure", info.get("brand", "Other/unknown"), guess)
        count = min(len(raw), frames_per_session)
        indices = sorted({round(i * (len(raw)-1) / max(1, count-1)) for i in range(count)})
        scores = info.get("blur_scores", [])
        for idx in indices:
            image = raw[idx]
            frame_id = f"{sid}_{image.stem}"
            previous = get_frame(frame_id)
            if previous:
                update_frame(frame_id, file_path=str(image), bucket_path=str(image))
                continue
            frame = cv2.imread(str(image))
            if frame is None:
                raise ValueError(f"Unreadable frame: {image}")
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            score = float(scores[idx]) if idx < len(scores) else float(cv2.Laplacian(gray, cv2.CV_64F).var())
            fraction = idx / max(1, len(raw)-1)
            save_frame({"frame_id": frame_id, "sample_id": sid, "frame_number": idx,
                        "time_sec": idx / 15, "category": "early" if fraction < 1/3 else "middle" if fraction < 2/3 else "late",
                        "file_path": str(image), "bucket_path": str(image), "blur_score": score,
                        "is_selected": 0, "is_side_facing": 1})
            frames_added += 1
        imported += 1
    return {"sessions": imported, "frames_added": frames_added, "sessions_without_raw_frames": skipped,
            "next_step": "Admin Review → select frames → Annotation → Dataset Builder → Training Lab"}
