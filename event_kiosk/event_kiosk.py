"""
Evergreen Recycling Event Kiosk
================================
A kiosk app for live events. Kids throw a recyclable into the bin,
the camera captures the throw, AI analyzes every frame (blur, edges,
sharpness), the kid labels the brand, and it all goes into the dataset.

Every session is saved as:
    event_frames/#N Entry Amazeum Training EverGreen/
        raw/        ← every raw frame as .jpg
        edge/       ← every edge-annotated frame as .jpg
        throw.mp4   ← full video of the throw
        labels.csv  ← one row per frame with brand + sharpness label
        info.json   ← brand, type, blur scores, timestamp

Run:
    streamlit run event_kiosk.py --server.headless true

States:
    READY → RECORDING → PROCESSING → SHOW_ANALYSIS → LABEL → DASHBOARD → READY
"""

import streamlit as st
import cv2
import numpy as np
import os
import sys
import sqlite3
import json
import io
import csv
import re
import time
import base64
import platform
import random
import subprocess
import zipfile
import tempfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import pandas as pd
from ultralytics import YOLO

from throw_tracker import ThrowTracker, ThrowWatcher
from view_correction import correct_view, draw_corners, load_view, save_view, valid_corners

# Force AVFoundation on macOS — the only backend that reliably sees USB webcams
_CV2_BACKEND = cv2.CAP_AVFOUNDATION if platform.system() == "Darwin" else cv2.CAP_ANY

# ─── Config ───────────────────────────────────────────────────────────────────
APP_DIR      = Path(__file__).resolve().parent
DATA_DIR     = Path(os.environ.get("EVERGREEN_KIOSK_DATA_DIR", str(APP_DIR))).expanduser().resolve()
DATASET_DB   = DATA_DIR / "event_dataset.db"
FRAMES_DIR   = DATA_DIR / "event_frames"
CAPTURE_SECS        = 4
_CAMERA_SCAN_RANGE  = range(6)   # indices to probe for available cameras
MAX_DISPLAY         = 8
TARGET_COUNT = 50
ITEM_TYPES   = ["PET Bottle", "Aluminum Can"]
ORIENTATION  = "Sideways"
VIDEO_FPS    = 15
MAX_UPLOAD_FRAMES = 600

# ─── Live AI Test Mode config ──────────────────────────────────────────────────
MODELS_DIR             = Path(__file__).resolve().parent / "models"
LIVE_FRAMES_DIR         = DATA_DIR / "event_frames_live_test"
LIVE_TEST_CONF_THRESHOLD = 0.35   # single tunable constant, adjust here only

# One detector replaces the old raw + edge pair. It looks down into the bin and
# boxes every item as one of TRASH_KINDS (trained in trash_classifier/).
TRASH_MODEL_PATH     = MODELS_DIR / "evergreen_trashcan.pt"
TRASH_MODEL_NAME     = "trashcan"
# Second model: names the material of each item as it is thrown in, from how it
# looks in flight (see throw_tracker.py). Optional — the kiosk runs without it.
THROW_MODEL_PATH     = MODELS_DIR / "evergreen_throw.pt"
TRASH_KINDS          = ("PET Plastic", "Aluminum", "Other")
KIND_MIN_FRAME_SHARE = 0.25   # a kind is "in the can" if seen in at least this share of keyframes
_KIND_COLOURS_BGR    = {"PET Plastic": (255, 140, 30), "Aluminum": (60, 60, 255), "Other": (80, 210, 60)}
_KIND_EMOJI          = {"PET Plastic": "♻️", "Aluminum": "🥫", "Other": "🗑️"}

# Session-state keys reset between one throw and the next — shared by
# Developer's "Ready for Next Throw" and Public's "Scan Another Item" so the
# two cleanup lists can't drift apart. Developer additionally pops
# f"_verified_{entry_number}", which doesn't exist in Public.
_THROW_SESSION_KEYS = (
    "captured_frames", "blur_scores", "edge_frames", "annotated_frames",
    "display_indices", "session_id", "session_dir", "entry_number",
    "_ai_results_entry", "_ai_per_frame", "_ai_winner", "_ai_verdict_conf",
    "_ai_summary", "_throw_tracker",
)


@st.cache_resource(show_spinner="Loading EverGreen AI model…")
def load_trash_model():
    return YOLO(str(TRASH_MODEL_PATH))


@st.cache_resource(show_spinner=False)
def load_throw_model():
    return YOLO(str(THROW_MODEL_PATH))


def detect_trash(model, image_bgr, conf: float = LIVE_TEST_CONF_THRESHOLD):
    """
    Runs the detector on one frame (numpy BGR array). Returns
    (detections, annotated_bgr_image); detections is a list of
    {"kind", "confidence", "box": (x1, y1, x2, y2)}, empty if nothing was found.
    """
    r = model(image_bgr, verbose=False, conf=conf)[0]
    annotated  = image_bgr.copy()
    detections = []
    if r.boxes is not None and len(r.boxes):
        thick = max(2, round(max(annotated.shape[:2]) / 400))
        scale = max(annotated.shape[:2]) / 1300
        for cls, c, box in zip(r.boxes.cls.cpu().numpy().astype(int),
                               r.boxes.conf.cpu().numpy(), r.boxes.xyxy.cpu().numpy()):
            kind = r.names[int(cls)]
            x1, y1, x2, y2 = (int(v) for v in box)
            colour = _KIND_COLOURS_BGR.get(kind, (255, 255, 255))
            cv2.rectangle(annotated, (x1, y1), (x2, y2), colour, thick)
            cv2.putText(annotated, f"{kind} {c * 100:.0f}%", (x1 + 4, max(y1 + int(30 * scale), 16)),
                        cv2.FONT_HERSHEY_SIMPLEX, max(scale, 0.45), colour, max(1, thick - 1), cv2.LINE_AA)
            detections.append({"kind": kind, "confidence": float(c), "box": (x1, y1, x2, y2)})
    return detections, annotated


def summarize_can(per_frame_detections: list[list[dict]]) -> dict:
    """
    per_frame_detections: one list of detections per keyframe. Returns
    {kind: {"present", "frames", "count", "confidence"}} for every kind:
      frames      keyframes in which the kind was detected at least once
      present     True if that is at least KIND_MIN_FRAME_SHARE of the keyframes
      count       median number of that kind visible per keyframe where it was seen
      confidence  mean confidence of that kind's detections
    """
    n_frames = len(per_frame_detections)
    summary  = {}
    for kind in TRASH_KINDS:
        counts = [sum(d["kind"] == kind for d in dets) for dets in per_frame_detections]
        seen   = sorted(c for c in counts if c)
        confs  = [d["confidence"] for dets in per_frame_detections for d in dets if d["kind"] == kind]
        summary[kind] = {
            "present":    bool(n_frames) and len(seen) / n_frames >= KIND_MIN_FRAME_SHARE,
            "frames":     len(seen),
            "count":      seen[len(seen) // 2] if seen else 0,
            "confidence": round(sum(confs) / len(confs), 4) if confs else 0.0,
        }
    return summary


def can_label(summary: dict) -> str | None:
    """'PET Plastic + Aluminum' style label of the kinds present; None for an empty can."""
    present = [k for k in TRASH_KINDS if summary.get(k, {}).get("present")]
    return " + ".join(present) if present else None


HITL_CONFIDENCE_THRESHOLD = 0.60
HITL_DETECTION_RATE_THRESHOLD = 0.50


def compute_review_flag(per_frame_detections: list[list[dict]]) -> tuple[float, float, bool, str | None]:
    """
    Decides whether a scan needs a human look, from two independent signals:

    confidence: mean confidence over every detection in every keyframe.
    detection_rate: fraction of keyframes with at least one detection.

    Flagged when detections exist but are unsure (confidence below
    HITL_CONFIDENCE_THRESHOLD), or when the keyframes disagree about whether
    anything is there at all (0 < detection_rate < HITL_DETECTION_RATE_THRESHOLD).
    A scan with no detections in any keyframe is an empty can, not a doubt.

    review_reason is None when not flagged, else one of:
    'low_confidence' | 'low_detection_rate' | 'low_confidence+low_detection_rate'.

    Returns (confidence, detection_rate, needs_review, review_reason).
    """
    confs = [d["confidence"] for dets in per_frame_detections for d in dets]
    confidence     = sum(confs) / len(confs) if confs else 0.0
    n_frames       = len(per_frame_detections)
    detection_rate = sum(1 for dets in per_frame_detections if dets) / n_frames if n_frames else 0.0

    low_conf = bool(confs) and confidence < HITL_CONFIDENCE_THRESHOLD
    low_rate = 0.0 < detection_rate < HITL_DETECTION_RATE_THRESHOLD
    review_reason = (
        "low_confidence+low_detection_rate" if low_conf and low_rate else
        "low_confidence"     if low_conf else
        "low_detection_rate" if low_rate else
        None
    )
    return confidence, detection_rate, low_conf or low_rate, review_reason


# ─── Database ─────────────────────────────────────────────────────────────────
_REQUIRED_COLS = {
    "id", "entry_number", "session_id", "folder_name",
    "item_type", "brand", "orientation", "timestamp",
    "frame_count", "blur_scores", "best_frames",
}


def _db() -> sqlite3.Connection:
    return sqlite3.connect(str(DATASET_DB))


def _create_items_table(conn: sqlite3.Connection) -> None:
    conn.execute("""
        CREATE TABLE items (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            entry_number INTEGER NOT NULL DEFAULT 0,
            session_id   TEXT    NOT NULL DEFAULT '',
            folder_name  TEXT    NOT NULL DEFAULT '',
            item_type    TEXT    NOT NULL DEFAULT '',
            brand        TEXT    NOT NULL DEFAULT '',
            orientation  TEXT    NOT NULL DEFAULT 'Sideways',
            timestamp    TEXT    NOT NULL DEFAULT '',
            frame_count  INTEGER          DEFAULT 0,
            blur_scores  TEXT             DEFAULT '[]',
            best_frames  TEXT             DEFAULT '[]'
        )
    """)


def _create_live_test_tables(conn: sqlite3.Connection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS live_inference_sessions (
            entry_number INTEGER PRIMARY KEY,
            timestamp TEXT NOT NULL,
            ensemble_class TEXT,
            ensemble_confidence REAL,
            raw_votes INTEGER,
            edge_votes INTEGER,
            staff_verified TEXT,        -- 'correct' | 'wrong' | 'unverified'
            session_folder TEXT
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS live_inference_predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            entry_number INTEGER NOT NULL,
            frame_index INTEGER NOT NULL,
            model_name TEXT NOT NULL,   -- 'trashcan' (older rows: 'raw' | 'edge')
            predicted_class TEXT,
            confidence REAL,
            FOREIGN KEY (entry_number) REFERENCES live_inference_sessions(entry_number)
        )
    """)


def _migrate_live_sessions_table(conn: sqlite3.Connection) -> None:
    """Additive-only migration for live_inference_sessions (Public/Developer
    mode + human-in-the-loop review columns). Safe to call on every launch —
    only adds columns that don't already exist. Existing rows backfill via
    each column's DEFAULT (source='developer' is correct for pre-existing
    rows: they were all staff test throws, not real visitors)."""
    existing = {row[1] for row in conn.execute("PRAGMA table_info(live_inference_sessions)")}
    new_cols = {
        "source":              "TEXT NOT NULL DEFAULT 'developer'",
        "raw_avg_confidence":  "REAL",
        "edge_avg_confidence": "REAL",
        "hitl_confidence":     "REAL",
        "detection_rate":      "REAL",
        "needs_review":        "INTEGER NOT NULL DEFAULT 0",
        "review_reason":       "TEXT",
        "reviewed":            "INTEGER NOT NULL DEFAULT 0",
        "corrected_class":     "TEXT",
    }
    for col, decl in new_cols.items():
        if col not in existing:
            conn.execute(f"ALTER TABLE live_inference_sessions ADD COLUMN {col} {decl}")


def init_db() -> None:
    conn = _db()
    try:
        tbl_exists = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='items'"
        ).fetchone()
        if tbl_exists:
            existing = {row[1] for row in conn.execute("PRAGMA table_info(items)")}
            if not _REQUIRED_COLS.issubset(existing):
                # Schema incompatible — migrate in place
                conn.execute("ALTER TABLE items RENAME TO items_old")
                _create_items_table(conn)
                common = (existing & _REQUIRED_COLS) - {"id"}
                if common:
                    cols = ", ".join(common)
                    conn.execute(
                        f"INSERT INTO items ({cols}) SELECT {cols} FROM items_old"
                    )
                conn.execute("DROP TABLE items_old")
        else:
            _create_items_table(conn)
        _create_live_test_tables(conn)
        _migrate_live_sessions_table(conn)
        conn.commit()
    finally:
        conn.close()


def get_next_entry_number() -> int:
    """Use MAX+1 so deleting rows never causes duplicate entry numbers."""
    conn = _db()
    try:
        row = conn.execute("SELECT MAX(entry_number) FROM items").fetchone()
        return (row[0] or 0) + 1
    finally:
        conn.close()


def save_item(
    entry_number: int,
    session_id:   str,
    folder_name:  str,
    item_type:    str,
    brand:        str,
    frame_count:  int,
    blur_scores:  list,
    best_frames:  list,
) -> None:
    conn = _db()
    try:
        conn.execute(
            """INSERT INTO items
                   (entry_number, session_id, folder_name, item_type, brand,
                    orientation, timestamp, frame_count, blur_scores, best_frames)
               VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (
                entry_number,
                session_id,
                folder_name,
                item_type,
                brand,
                ORIENTATION,
                datetime.now().isoformat(),
                frame_count,
                json.dumps([round(float(s), 1) for s in blur_scores]),
                json.dumps(list(best_frames)),
            ),
        )
        conn.commit()
    finally:
        conn.close()


def get_stats() -> tuple[list, dict]:
    conn = _db()
    try:
        by_brand = conn.execute("""
            SELECT item_type, brand, COUNT(*)
            FROM   items
            GROUP BY item_type, brand
            ORDER BY COUNT(*) ASC
        """).fetchall()
        by_type = dict(
            conn.execute(
                "SELECT item_type, COUNT(*) FROM items GROUP BY item_type"
            ).fetchall()
        )
        return by_brand, by_type
    finally:
        conn.close()


# ─── Live AI Test Mode — DB ────────────────────────────────────────────────────
def get_next_live_entry_number() -> int:
    """Separate counter from the training entry numbers — different sequence."""
    conn = _db()
    try:
        row = conn.execute(
            "SELECT MAX(entry_number) FROM live_inference_sessions"
        ).fetchone()
        return (row[0] or 0) + 1
    finally:
        conn.close()


def save_live_session(
    entry_number:         int,
    ensemble_class:       str | None,
    ensemble_confidence:  float,
    raw_votes:            int,
    edge_votes:           int,
    session_folder:       str,
    source:               str,          # 'public' | 'developer'
    raw_avg_confidence:   float,
    edge_avg_confidence:  float,
    hitl_confidence:      float,
    detection_rate:       float,
    needs_review:         bool,
    review_reason:        str | None,
) -> None:
    """ensemble_class = kinds found in the can joined with ' + ' (None = empty).
    raw_votes = keyframes with at least one detection; edge_votes is 0 since
    the single trash-can detector replaced the raw + edge pair (columns kept so
    older rows stay readable). Explicit upsert (not INSERT OR REPLACE) so a
    retried save on the same entry_number — after a partial failure, or the
    same throw resolving its inference twice — updates the throw's own data
    without ever clobbering staff_verified/reviewed/corrected_class, which
    live on a slower, human timescale and must survive a retry untouched."""
    conn = _db()
    try:
        conn.execute(
            """INSERT INTO live_inference_sessions
                   (entry_number, timestamp, ensemble_class, ensemble_confidence,
                    raw_votes, edge_votes, staff_verified, session_folder,
                    source, raw_avg_confidence, edge_avg_confidence,
                    hitl_confidence, detection_rate, needs_review, review_reason)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(entry_number) DO UPDATE SET
                   timestamp=excluded.timestamp,
                   ensemble_class=excluded.ensemble_class,
                   ensemble_confidence=excluded.ensemble_confidence,
                   raw_votes=excluded.raw_votes,
                   edge_votes=excluded.edge_votes,
                   session_folder=excluded.session_folder,
                   source=excluded.source,
                   raw_avg_confidence=excluded.raw_avg_confidence,
                   edge_avg_confidence=excluded.edge_avg_confidence,
                   hitl_confidence=excluded.hitl_confidence,
                   detection_rate=excluded.detection_rate,
                   needs_review=excluded.needs_review,
                   review_reason=excluded.review_reason
               -- staff_verified, reviewed, corrected_class deliberately excluded:
               -- once a human has set them, a retried save must never wipe them
            """,
            (
                entry_number,
                datetime.now().isoformat(),
                ensemble_class,
                ensemble_confidence,
                raw_votes,
                edge_votes,
                "unverified",
                session_folder,
                source,
                raw_avg_confidence,
                edge_avg_confidence,
                hitl_confidence,
                detection_rate,
                int(needs_review),
                review_reason,
            ),
        )
        conn.commit()
    finally:
        conn.close()


def save_live_predictions(entry_number: int, prediction_rows: list[dict]) -> None:
    """Idempotent: clears any rows from an earlier partial save of this entry."""
    conn = _db()
    try:
        conn.execute(
            "DELETE FROM live_inference_predictions WHERE entry_number = ?",
            (entry_number,),
        )
        conn.executemany(
            """INSERT INTO live_inference_predictions
                   (entry_number, frame_index, model_name, predicted_class, confidence)
               VALUES (?,?,?,?,?)""",
            [
                (
                    row["entry_number"], row["frame_index"], row["model"],
                    row["predicted_class"] or None, row["confidence"],
                )
                for row in prediction_rows
            ],
        )
        conn.commit()
    finally:
        conn.close()


def update_live_verification(entry_number: int, staff_verified: str) -> None:
    conn = _db()
    try:
        conn.execute(
            "UPDATE live_inference_sessions SET staff_verified = ? WHERE entry_number = ?",
            (staff_verified, entry_number),
        )
        conn.commit()
    finally:
        conn.close()


def get_live_accuracy_tally_today() -> tuple[int, int, int]:
    """Returns (correct, wrong, skipped) for sessions created today."""
    today = datetime.now().strftime("%Y-%m-%d")
    conn = _db()
    try:
        rows = conn.execute(
            "SELECT staff_verified, COUNT(*) FROM live_inference_sessions "
            "WHERE timestamp LIKE ? GROUP BY staff_verified",
            (f"{today}%",),
        ).fetchall()
        counts = dict(rows)
        return (
            counts.get("correct", 0),
            counts.get("wrong", 0),
            counts.get("unverified", 0),
        )
    finally:
        conn.close()


def get_public_impact_stats() -> tuple[int, int]:
    """(all_time_public_throws, today_public_throws) — source='public' only.
    Deliberately excludes Training and Developer-mode throws so this number
    reflects real visitor interactions, never inflated with staff test data."""
    today = datetime.now().strftime("%Y-%m-%d")
    conn = _db()
    try:
        all_time = conn.execute(
            "SELECT COUNT(*) FROM live_inference_sessions WHERE source = 'public'"
        ).fetchone()[0]
        today_count = conn.execute(
            "SELECT COUNT(*) FROM live_inference_sessions "
            "WHERE source = 'public' AND timestamp LIKE ?",
            (f"{today}%",),
        ).fetchone()[0]
        return all_time, today_count
    finally:
        conn.close()


def get_full_stats_breakdown() -> dict:
    """{'training': N, 'developer': N, 'public': N, 'total': N} — Developer's
    home-screen view of the whole dataset, split by source."""
    conn = _db()
    try:
        training  = conn.execute("SELECT COUNT(*) FROM items").fetchone()[0]
        developer = conn.execute(
            "SELECT COUNT(*) FROM live_inference_sessions WHERE source = 'developer'"
        ).fetchone()[0]
        public = conn.execute(
            "SELECT COUNT(*) FROM live_inference_sessions WHERE source = 'public'"
        ).fetchone()[0]
    finally:
        conn.close()
    return {
        "training": training, "developer": developer, "public": public,
        "total": training + developer + public,
    }


def get_review_queue() -> list[dict]:
    """Flagged throws awaiting operator review, oldest first."""
    conn = _db()
    try:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM live_inference_sessions "
            "WHERE needs_review = 1 AND reviewed = 0 "
            "ORDER BY timestamp ASC"
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def resolve_review_item(entry_number: int, corrected_class: str) -> None:
    """Records the operator's correction as durable ground truth on the row."""
    conn = _db()
    try:
        conn.execute(
            "UPDATE live_inference_sessions SET reviewed = 1, corrected_class = ? "
            "WHERE entry_number = ?",
            (corrected_class, entry_number),
        )
        conn.commit()
    finally:
        conn.close()


# ─── Frame Analysis ───────────────────────────────────────────────────────────
def blur_score(frame: np.ndarray) -> float:
    if frame is None or frame.size == 0:
        return 0.0
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def edge_overlay(frame: np.ndarray) -> np.ndarray:
    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blr   = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blr, 40, 120)
    out   = frame.copy()
    out[edges > 0] = [0, 230, 80]
    return out


def annotate_frame(frame: np.ndarray, score: float,
                   idx: int, total: int) -> np.ndarray:
    bar = frame.copy()
    h, w = frame.shape[:2]
    cv2.rectangle(bar, (0, 0), (w, 56), (0, 0, 0), -1)
    cv2.addWeighted(bar, 0.65, frame, 0.35, 0, frame)
    label  = f"Frame {idx+1}/{total}  |  Sharpness: {score:.0f}"
    status = ("SHARP ✓"             if score > 150
              else "BLURRY — fast motion" if score < 50
              else "MID")
    color  = ((0, 210, 90)  if score > 150
              else (0, 70, 255)  if score < 50
              else (0, 160, 255))
    cv2.putText(frame, label,  (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.58, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, status, (8, 46), cv2.FONT_HERSHEY_SIMPLEX,
                0.58, color, 2, cv2.LINE_AA)
    return frame


def pick_display_frames(n_total: int, n: int = MAX_DISPLAY) -> list[int]:
    if n_total == 0:
        return []
    if n_total <= n:
        return list(range(n_total))
    step = n_total // n
    return [i * step for i in range(n)]


# ─── Session Folder ───────────────────────────────────────────────────────────
def make_session_folder(entry_number: int) -> Path:
    name = f"#{entry_number} Entry Amazeum Training EverGreen"
    path = FRAMES_DIR / name
    (path / "raw").mkdir(parents=True, exist_ok=True)
    (path / "edge").mkdir(parents=True, exist_ok=True)
    return path


def write_throw_video(session_dir: Path, raw_frames: list[np.ndarray]) -> None:
    if not raw_frames:
        return
    h, w   = raw_frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vpath  = str(session_dir / "throw.mp4")
    writer = cv2.VideoWriter(vpath, fourcc, VIDEO_FPS, (w, h))
    if writer.isOpened():
        for f in raw_frames:
            if f is not None and f.shape[:2] == (h, w):
                writer.write(f)
    writer.release()


def save_all_frames(
    session_dir: Path,
    raw_frames:  list[np.ndarray],
    edge_frames: list[np.ndarray],
) -> None:
    for i, frame in enumerate(raw_frames):
        cv2.imwrite(str(session_dir / "raw" / f"frame_{i:04d}.jpg"), frame)

    for i, frame in enumerate(edge_frames):
        cv2.imwrite(str(session_dir / "edge" / f"frame_{i:04d}.jpg"), frame)

    write_throw_video(session_dir, raw_frames)


# ─── Live AI Test Mode — Session Folder ────────────────────────────────────────
def make_live_session_folder(entry_number: int) -> Path:
    name = f"#{entry_number} Entry Amazeum LIVE TEST EverGreen"
    path = LIVE_FRAMES_DIR / name
    (path / "raw").mkdir(parents=True, exist_ok=True)
    (path / "edge").mkdir(parents=True, exist_ok=True)
    return path


def save_live_keyframes(
    session_dir:  Path,
    raw_frames:   list[np.ndarray],
    edge_frames:  list[np.ndarray],
    keyframe_idx: list[int],
) -> None:
    """Saves only the selected keyframes (not all ~120 captured frames)."""
    for idx in keyframe_idx:
        cv2.imwrite(str(session_dir / "raw"  / f"frame_{idx:04d}.jpg"), raw_frames[idx])
        cv2.imwrite(str(session_dir / "edge" / f"frame_{idx:04d}.jpg"), edge_frames[idx])


def save_live_predictions_csv(session_dir: Path, prediction_rows: list[dict]) -> None:
    fieldnames = ["entry_number", "frame_index", "model", "predicted_class", "confidence"]
    with open(session_dir / "predictions.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in prediction_rows:
            writer.writerow({k: row[k] for k in fieldnames})


def save_live_info_json(
    session_dir:          Path,
    entry_number:         int,
    ensemble_class:       str | None,
    ensemble_confidence:  float,
    breakdown:            dict,
    staff_verified:       str,
    session_id:           str,
) -> None:
    info = {
        "entry_number":        entry_number,
        "folder":               session_dir.name,
        "ensemble_class":       ensemble_class,
        "ensemble_confidence":  round(ensemble_confidence, 4),
        "breakdown":            breakdown,
        "staff_verified":       staff_verified,
        "timestamp":            datetime.now().isoformat(),
        "session_id":           session_id,
    }
    with open(session_dir / "info.json", "w") as f:
        json.dump(info, f, indent=2)


def update_live_info_verification(session_dir: Path, staff_verified: str) -> None:
    """Keep info.json in sync with the DB when staff verify a verdict, so a
    downloaded session zip carries the verification too."""
    try:
        path = session_dir / "info.json"
        info = json.loads(path.read_text())
        info["staff_verified"] = staff_verified
        path.write_text(json.dumps(info, indent=2))
    except Exception:
        pass  # file sync is best-effort; the DB row is the source of truth


def save_info_json(
    session_dir:  Path,
    brand:        str,
    item_type:    str,
    entry_number: int,
    blur_scores:  list[float],
    frame_count:  int,
    session_id:   str,
) -> None:
    ts         = datetime.now().isoformat()
    safe_blurs = [round(float(s), 1) for s in blur_scores]

    info = {
        "entry_number":      entry_number,
        "folder":            session_dir.name,
        "brand":             brand,
        "item_type":         item_type,
        "orientation":       ORIENTATION,
        "timestamp":         ts,
        "session_id":        session_id,
        "frame_count":       frame_count,
        "blur_scores":       safe_blurs,
        "sharpest_score":    max(safe_blurs) if safe_blurs else 0.0,
        "sharp_frame_count": sum(1 for s in safe_blurs if s > 150),
    }
    with open(session_dir / "info.json", "w") as f:
        json.dump(info, f, indent=2)

    # labels.csv — one row per frame; skip if no frames
    if frame_count == 0:
        return

    fieldnames = [
        "entry_number", "frame_index", "raw_file", "edge_file", "video_file",
        "brand", "item_type", "orientation", "sharpness", "sharpness_tag",
        "timestamp", "session_id",
    ]
    csv_path = session_dir / "labels.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for i in range(frame_count):
            b   = safe_blurs[i] if i < len(safe_blurs) else 0.0
            tag = "sharp" if b > 150 else ("blurry" if b < 50 else "mid")
            writer.writerow({
                "entry_number":  entry_number,
                "frame_index":   i,
                "raw_file":      f"raw/frame_{i:04d}.jpg",
                "edge_file":     f"edge/frame_{i:04d}.jpg",
                "video_file":    "throw.mp4",
                "brand":         brand,
                "item_type":     item_type,
                "orientation":   ORIENTATION,
                "sharpness":     b,
                "sharpness_tag": tag,
                "timestamp":     ts,
                "session_id":    session_id,
            })


# ─── Download ZIP ─────────────────────────────────────────────────────────────
def build_zip(session_dir: Path) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        if session_dir.exists():
            for file in sorted(session_dir.rglob("*")):
                if file.is_file():
                    zf.write(file, arcname=file.relative_to(session_dir.parent))
    buf.seek(0)
    return buf.read()


def build_all_zip() -> tuple[bytes, int]:
    if not FRAMES_DIR.exists():
        return b"", 0
    session_dirs = sorted(
        [d for d in FRAMES_DIR.iterdir() if d.is_dir()],
        key=lambda d: d.name,
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for sd in session_dirs:
            for file in sorted(sd.rglob("*")):
                if file.is_file():
                    zf.write(file, arcname=file.relative_to(FRAMES_DIR.parent))
    buf.seek(0)
    return buf.read(), len(session_dirs)


# ─── Camera Detection ─────────────────────────────────────────────────────────
def _avfoundation_device_names() -> dict[int, str]:
    """
    Ask ffmpeg to list AVFoundation video devices and return {index: name}.
    Works on macOS only; returns {} if ffmpeg is not installed.
    """
    names: dict[int, str] = {}
    try:
        result = subprocess.run(
            ["ffmpeg", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
            capture_output=True, text=True, timeout=5,
        )
        in_video = False
        for line in result.stderr.splitlines():
            if "AVFoundation video devices" in line:
                in_video = True
                continue
            if "AVFoundation audio devices" in line:
                break
            if in_video:
                m = re.search(r'\[(\d+)\]\s+(.+)', line)
                if m:
                    names[int(m.group(1))] = m.group(2).strip()
    except Exception:
        pass
    return names


# One authoritative discovery pipeline. Source priority:
#   1. AVFoundation via pyobjc  — real names, stable unique IDs, device types
#   2. ffmpeg device list       — real names, index order only
#   3. blind index probing      — generic labels, last resort
#
# Every camera is a dict: {"index", "name", "unique_id", "kind"} where kind is
# one of "builtin" / "usb" / "continuity" / "unknown".

CAMERA_KIND_META = {
    "builtin":    ("💻", "Built-in Camera"),
    "usb":        ("🔌", "USB Camera"),
    "continuity": ("📱", "Continuity Camera"),
    "unknown":    ("🎥", "Camera"),
}

# Default-pick priority. "continuity" is deliberately absent: an iPhone is
# never auto-selected unless it is literally the only camera available.
_DEFAULT_KIND_PRIORITY = ("usb", "builtin", "unknown")


def camera_authorization_status() -> str:
    """'authorized' / 'denied' / 'undetermined' / 'unknown' (non-mac or no pyobjc)."""
    if platform.system() != "Darwin":
        return "unknown"
    try:
        import AVFoundation as AVF
        status = AVF.AVCaptureDevice.authorizationStatusForMediaType_(AVF.AVMediaTypeVideo)
        return {0: "undetermined", 1: "denied", 2: "denied", 3: "authorized"}.get(int(status), "unknown")
    except Exception:
        return "unknown"


def request_camera_access() -> None:
    """Ask macOS to show its camera permission prompt if it has never been asked.
    Without this the status stays 'undetermined' forever on screens that wait
    for permission before opening the camera, so the prompt would never appear."""
    if camera_authorization_status() != "undetermined":
        return
    try:
        import AVFoundation as AVF
        AVF.AVCaptureDevice.requestAccessForMediaType_completionHandler_(AVF.AVMediaTypeVideo, lambda granted: None)
    except Exception:
        pass


def _classify_camera_name(name: str) -> str:
    n = name.lower()
    if "iphone" in n or "ipad" in n or "continuity" in n:
        return "continuity"
    if "built-in" in n or "facetime" in n or "macbook" in n or "imac" in n:
        return "builtin"
    return "usb"


def _cameras_via_pyobjc() -> list[dict] | None:
    """
    Enumerate cameras with AVFoundation (pyobjc). Returns None if pyobjc is
    unavailable so callers can fall back. Requests exactly the device types
    OpenCV's AVFoundation backend enumerates (built-in wide angle, then
    external) — that discovery order IS the cv2.VideoCapture index order.
    Desk View pseudo-cameras are not in OpenCV's list, so they get no index
    and are not shown. Never raises.
    """
    try:
        import AVFoundation as AVF
    except ImportError:
        return None
    try:
        type_names = [
            "AVCaptureDeviceTypeBuiltInWideAngleCamera",
            "AVCaptureDeviceTypeExternalUnknown",   # macOS < 14 name
            "AVCaptureDeviceTypeExternal",          # macOS 14+ name
            "AVCaptureDeviceTypeContinuityCamera",  # defensive; usually aliases External
        ]
        types = []
        for t in type_names:
            v = getattr(AVF, t, None)
            if v is not None and v not in types:
                types.append(v)
        session = AVF.AVCaptureDeviceDiscoverySession.discoverySessionWithDeviceTypes_mediaType_position_(
            types, AVF.AVMediaTypeVideo, AVF.AVCaptureDevicePositionUnspecified
        )
        cameras: list[dict] = []
        seen_ids: set[str] = set()
        for device in session.devices():
            unique_id = str(device.uniqueID())
            if unique_id in seen_ids:
                continue
            seen_ids.add(unique_id)
            device_type = str(device.deviceType())
            name = str(device.localizedName())
            is_continuity = bool(
                device.respondsToSelector_("isContinuityCamera")
                and device.isContinuityCamera()
            )
            model_id = str(device.modelID() or "")
            if is_continuity or "ContinuityCamera" in device_type or model_id.startswith(("iPhone", "iPad")):
                kind = "continuity"
            elif "BuiltIn" in device_type:
                kind = "builtin"
            elif "External" in device_type:
                kind = "usb"
            else:
                kind = _classify_camera_name(name)
            cameras.append({
                "index":     len(cameras),
                "name":      name,
                "unique_id": unique_id,
                "kind":      kind,
            })
        return cameras
    except Exception:
        return None


def _cameras_via_ffmpeg() -> list[dict] | None:
    """
    Fallback: names from ffmpeg's AVFoundation device list. ffmpeg's list also
    contains Desk View and screen-capture entries that OpenCV cannot open —
    they are filtered out and cv2 indices are assigned over what remains.
    Returns None when ffmpeg produced nothing.
    """
    names = _avfoundation_device_names()
    if not names:
        return None
    cameras: list[dict] = []
    for _, name in sorted(names.items()):
        low = name.lower()
        if "capture screen" in low or "desk view" in low:
            continue
        cameras.append({
            "index":     len(cameras),
            "name":      name,
            "unique_id": "",
            "kind":      _classify_camera_name(name),
        })
    return cameras


def _cameras_via_probe() -> list[dict]:
    """Last resort: open-and-read probe over a small index range, generic labels."""
    cameras: list[dict] = []
    for idx in _CAMERA_SCAN_RANGE:
        try:
            cap = cv2.VideoCapture(idx, _CV2_BACKEND)
        except Exception:
            continue
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                cameras.append({
                    "index":     idx,
                    "name":      f"Camera {idx}",
                    "unique_id": "",
                    "kind":      "unknown",
                })
        cap.release()
    return cameras


def discover_cameras() -> list[dict]:
    """THE camera-discovery function — every part of the app goes through this."""
    if platform.system() == "Darwin":
        cameras = _cameras_via_pyobjc()
        if cameras is None:
            cameras = _cameras_via_ffmpeg()
        if cameras is not None:
            return cameras
    return _cameras_via_probe()


def camera_key(cam: dict) -> str:
    """Stable identity for a camera across index shifts."""
    return cam["unique_id"] or cam["name"]


def pick_default_camera(cameras: list[dict]) -> dict | None:
    """USB first, then built-in. Continuity (iPhone) only if nothing else exists."""
    for kind in _DEFAULT_KIND_PRIORITY:
        for cam in cameras:
            if cam["kind"] == kind:
                return cam
    return cameras[0] if cameras else None


def resolve_selected_camera(cameras: list[dict]) -> dict | None:
    """
    Re-match the persisted selection against a fresh camera list — by unique_id
    first, then by name (indices may have shifted; identity may not). Returns
    None if the selected camera is gone. NEVER substitutes a different camera.
    """
    sel = st.session_state.get("selected_camera")
    if not sel:
        return None
    if sel.get("unique_id"):
        for cam in cameras:
            if cam["unique_id"] == sel["unique_id"]:
                return cam
    for cam in cameras:
        if cam["name"] == sel.get("name"):
            return cam
    return None


# ── Selection persistence on disk (survives kiosk restarts) ───────────────────
CAMERA_SELECTION_FILE = DATA_DIR / "camera_selection.json"

# Exit code that tells run_kiosk.sh "relaunch me" (vs. a real crash / Ctrl-C).
KIOSK_RESTART_EXIT_CODE = 42


def save_camera_selection_to_disk(sel: dict) -> None:
    try:
        with open(CAMERA_SELECTION_FILE, "w") as f:
            json.dump(sel, f)
    except Exception:
        pass  # persistence is best-effort; never let it break the kiosk


def load_camera_selection_from_disk() -> dict | None:
    try:
        with open(CAMERA_SELECTION_FILE) as f:
            sel = json.load(f)
        if isinstance(sel, dict) and "name" in sel:
            return sel
    except Exception:
        pass
    return None


# ── Public Mode operator settings (Developer-only, disk-persisted) ────────────
PUBLIC_SETTINGS_FILE = DATA_DIR / "public_mode_settings.json"
_PUBLIC_SETTINGS_DEFAULTS = {"camera_feed": True, "impact_counter": True, "facts": True}


# Camera-angle correction (see view_correction.py): staff mark the four corners
# of the bin floor once and every camera frame is straightened before the AI sees it.
CAMERA_VIEW_FILE = DATA_DIR / "camera_view.json"


def straighten(frame: np.ndarray) -> np.ndarray:
    """The frame as if the camera looked straight down (unchanged when the correction is off)."""
    return correct_view(frame, load_view(CAMERA_VIEW_FILE))


def save_public_settings(settings: dict) -> None:
    try:
        with open(PUBLIC_SETTINGS_FILE, "w") as f:
            json.dump(settings, f)
    except Exception:
        pass  # persistence is best-effort; never let it break the kiosk


def load_public_settings() -> dict:
    try:
        with open(PUBLIC_SETTINGS_FILE) as f:
            settings = json.load(f)
        if isinstance(settings, dict):
            return {**_PUBLIC_SETTINGS_DEFAULTS, **settings}
    except Exception:
        pass
    return dict(_PUBLIC_SETTINGS_DEFAULTS)


def _fresh_camera_names_subprocess() -> set[str] | None:
    """
    Camera names as seen by a BRAND-NEW process — the ground truth. macOS
    AVFoundation snapshots the device list per process: cameras plugged in
    after this server started are invisible to it (and to OpenCV inside it)
    until the process restarts. ffmpeg first; python+pyobjc subprocess as
    backup. Returns None when no fresh source is available.
    """
    ffmpeg_cams = _cameras_via_ffmpeg()
    if ffmpeg_cams is not None:
        return {c["name"] for c in ffmpeg_cams}
    try:
        code = (
            "import AVFoundation as AVF, json;"
            "s=AVF.AVCaptureDeviceDiscoverySession."
            "discoverySessionWithDeviceTypes_mediaType_position_("
            "[t for t in [getattr(AVF,n,None) for n in ("
            "'AVCaptureDeviceTypeBuiltInWideAngleCamera',"
            "'AVCaptureDeviceTypeExternalUnknown',"
            "'AVCaptureDeviceTypeExternal',"
            "'AVCaptureDeviceTypeContinuityCamera')] if t],"
            "AVF.AVMediaTypeVideo, AVF.AVCaptureDevicePositionUnspecified);"
            "print(json.dumps([str(d.localizedName()) for d in s.devices()]))"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=15,
        )
        if result.returncode == 0:
            return set(json.loads(result.stdout.strip()))
    except Exception:
        pass
    return None


def detect_camera_staleness(cameras: list[dict]) -> tuple[list[str], list[str]]:
    """
    Compare this process's camera list against a fresh subprocess's view.
    Returns (missing, ghosts): `missing` = connected cameras this stale server
    can't see yet; `ghosts` = cameras the server still lists but that are gone.
    Either one means the kiosk needs a restart to get a correct device list.
    """
    if platform.system() != "Darwin":
        return [], []
    fresh = _fresh_camera_names_subprocess()
    if fresh is None:
        return [], []
    ours = {c["name"] for c in cameras}
    missing = sorted(fresh - ours)
    ghosts  = sorted(ours - fresh)
    return missing, ghosts


# ─── State ────────────────────────────────────────────────────────────────────
def get_state() -> str:
    return st.session_state.get("state", "READY")


def set_state(s: str) -> None:
    st.session_state["state"] = s


# ─── Render helpers — every screen composes from these ─────────────────────────
# These are the only functions that emit raw HTML through st.markdown. Screens
# never write inline styles — that way the design system stays in inject_css().
def hero_title(eyebrow: str | None = None) -> None:
    """The main EverGreen wordmark. Always centered, always the focal point."""
    eb = f'<div class="k-eyebrow">{eyebrow}</div>' if eyebrow else ""
    st.markdown(
        f'{eb}<div class="k-title">'
        f'<span class="glyph">♻</span> EVERGREEN'
        f'</div>',
        unsafe_allow_html=True,
    )


def section_title(text: str) -> None:
    st.markdown(
        f'<div class="k-section"><span class="dot"></span>{text}</div>',
        unsafe_allow_html=True,
    )


def stat_row(**stats) -> None:
    """Centered row of muted stats. Pass as kwargs: stat_row(training=12, public=4)."""
    parts = "".join(
        f'<span class="stat"><strong>{v}</strong> {k}</span>'
        for k, v in stats.items()
    )
    st.markdown(f'<div class="k-stat-row">{parts}</div>', unsafe_allow_html=True)


def confetti_burst(n: int = 18) -> str:
    """Inline confetti dots for the verdict card. Each <i> gets randomized
    final-position vars so they explode outward in different directions."""
    import random as _r
    palette = ["#34d399", "#fbbf24", "#6ee7b7", "#fb7185", "#10b981", "#fde68a"]
    pieces = []
    for _ in range(n):
        dx = _r.randint(-180, 180)
        dy = _r.randint(-180, 180)
        rot = _r.randint(-540, 540)
        delay = _r.uniform(0, 0.15)
        color = _r.choice(palette)
        pieces.append(
            f'<i style="--cx:{dx}px;--cy:{dy}px;--cr:{rot}deg;'
            f'background:{color};animation-delay:{delay:.2f}s"></i>'
        )
    return f'<div class="confetti">{"".join(pieces)}</div>'


def verdict_card(
    emoji: str,
    title_html: str,
    sub: str,
    meta: str | None = None,
    *,
    compact: bool = False,
    confetti: bool = True,
) -> None:
    """The emotional-peak moment. Large emoji, bold display title, friendly
    sub-line, optional meta pill. confetti=True adds the burst on top."""
    klass = "k-verdict" + (" k-verdict--compact" if compact else "")
    meta_html = f'<div class="v-meta">{meta}</div>' if meta else ""
    confetti_html = confetti_burst() if confetti else ""
    st.markdown(
        f'<div class="{klass}">'
        f'{confetti_html}'
        f'<div class="v-emoji">{emoji}</div>'
        f'<h1 class="v-title">{title_html}</h1>'
        f'<div class="v-sub">{sub}</div>'
        f'{meta_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


def saved_toast(entry_number: int, brand: str, item_type: str) -> None:
    """The quieter 'saved to dataset' confirmation — used on the Training Mode
    dashboard after a kid labels their throw."""
    st.markdown(
        f'<div class="k-saved">'
        f'<div class="v-title" style="color:var(--mint);">✓ Saved</div>'
        f'<div class="v-sub" style="color:var(--ink);">'
        f'Entry <strong style="color:var(--brand);">#{entry_number}</strong> · '
        f'{brand} ({item_type})</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def balance_card(name: str, count: int, goal: int) -> str:
    """One half of the dataset-balance panel on the dashboard."""
    pct = min(count / goal, 1.0) if goal else 0.0
    return (
        f'<div class="b-card">'
        f'<div class="b-name">{name}</div>'
        f'<div class="b-count">{count}</div>'
        f'<div class="b-bar"><div style="width:{pct*100:.0f}%"></div></div>'
        f'<div class="b-goal">Goal: {goal}</div>'
        f'</div>'
    )


def next_up_card(emoji: str, title: str, desc: str) -> None:
    st.markdown(
        f'<div class="k-next">'
        f'<div class="n-emoji">{emoji}</div>'
        f'<div class="n-text">'
        f'<div class="n-title">{title}</div>'
        f'<div class="n-desc">{desc}</div>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def camera_pill(is_live: bool) -> str:
    return '<div class="cam-live">LIVE</div>' if is_live else ""


def _b64_jpeg(bgr_image) -> str:
    """Encode a BGR ndarray to a base64 data URI for inline <img> embedding.
    Used by the AI analysis screen to render model-annotated frames without
    forcing Streamlit's st.image widget (which doesn't compose well with HTML
    rows containing two side-by-side annotated frames)."""
    _, buf = cv2.imencode(".jpg", bgr_image, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return base64.b64encode(buf).decode()


# ─── CSS — EverGreen Design System ────────────────────────────────────────────
# Tokens first (Phase 2), then components (Phase 7), then motion (Phase 5).
# Every visual decision traces back to a token — never hardcode a color twice.
def inject_css() -> None:
    st.markdown("""
    <style>
    /* ── TOKENS ───────────────────────────────────────────────────────────── */
    :root {
      --bg-0:        #07110d;   /* page — deepest forest */
      --bg-1:        #0d1d17;   /* card surface */
      --bg-2:        #142a22;   /* raised / hover */
      --bg-3:        #1c372c;   /* input */
      --line:        #224038;   /* hairline */
      --line-soft:   #18302a;   /* subtle separator */
      --ink:         #eaf3ed;   /* primary text */
      --ink-2:       #a7bcb2;   /* secondary */
      --ink-3:       #6b8077;   /* muted / caption */
      --brand:       #34d399;   /* emerald — the EVERGREEN */
      --brand-2:     #10b981;   /* pressed / deep */
      --brand-3:     #064e3b;   /* brand wash bg */
      --gold:        #fbbf24;   /* celebration accent */
      --gold-2:      #f59e0b;
      --coral:       #fb7185;   /* live indicator */
      --rose:        #f87171;   /* danger */
      --mint:        #6ee7b7;   /* success */

      --r-sm: 8px;  --r-md: 14px;  --r-lg: 22px;  --r-xl: 32px;  --r-pill: 999px;

      --shadow-1: 0 1px 2px rgba(0,0,0,.35);
      --shadow-2: 0 8px 24px rgba(0,0,0,.45);
      --shadow-3: 0 18px 48px rgba(0,0,0,.55);
      --shadow-brand: 0 0 0 1px rgba(52,211,153,.35), 0 8px 32px rgba(52,211,153,.18);
      --shadow-gold:  0 0 0 1px rgba(251,191,36,.35), 0 12px 40px rgba(251,191,36,.20);

      --ease-out:   cubic-bezier(0.16, 1, 0.3, 1);
      --ease-spring: cubic-bezier(0.34, 1.56, 0.64, 1);
      --d-1: 150ms; --d-2: 260ms; --d-3: 480ms; --d-4: 720ms;
    }

    /* ── FONTS — loaded via Google Fonts; degrade gracefully ─────────────── */
    @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,700;9..144,900&family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');

    /* ── BASE ────────────────────────────────────────────────────────────── */
    html, body, [class*="css"]  {
      font-family: "Inter", system-ui, -apple-system, sans-serif;
      color: var(--ink);
    }
    .stApp { background:
      radial-gradient(1200px 600px at 50% -10%, rgba(52,211,153,.08), transparent 60%),
      radial-gradient(900px 500px at 100% 100%, rgba(251,191,36,.05), transparent 60%),
      var(--bg-0);
      background-attachment: fixed;
    }
    #MainMenu, footer, header { visibility: hidden; }
    .block-container { padding-top: 1.5rem; padding-bottom: 1rem; max-width: 1180px; }

    /* ── TYPOGRAPHY ──────────────────────────────────────────────────────── */
    .k-title {
      font-family: "Fraunces", Georgia, serif;
      font-weight: 900; font-style: normal; font-variation-settings: "opsz" 144;
      font-size: clamp(2.4rem, 5vw, 3.6rem);
      text-align: center; letter-spacing: -0.025em; line-height: 1.05;
      color: var(--ink); margin: 0 0 .25rem;
    }
    .k-title .glyph {
      background: linear-gradient(135deg, var(--brand) 0%, var(--mint) 50%, var(--gold) 100%);
      -webkit-background-clip: text; background-clip: text; color: transparent;
      filter: drop-shadow(0 0 24px rgba(52,211,153,.25));
    }
    .k-sub {
      font-family: "Inter", sans-serif; font-weight: 500;
      font-size: clamp(1rem, 1.6vw, 1.2rem);
      text-align: center; color: var(--ink-2); margin: 0 0 1.5rem; letter-spacing: 0.01em;
    }
    .k-eyebrow {
      text-align: center; font-size: .72rem; font-weight: 700;
      text-transform: uppercase; letter-spacing: .22em;
      color: var(--brand); margin-bottom: .6rem;
    }
    .k-section {
      font-family: "Fraunces", Georgia, serif; font-weight: 700;
      font-size: 1.5rem; letter-spacing: -0.01em; color: var(--ink);
      margin: 1.2rem 0 .8rem; display: flex; align-items: center; gap: .5rem;
    }
    .k-section .dot {
      width: 8px; height: 8px; border-radius: 50%;
      background: var(--brand); box-shadow: 0 0 12px var(--brand);
    }
    .k-muted { color: var(--ink-3); }
    .k-mono { font-family: "JetBrains Mono", monospace; }

    /* ── HERO PANEL (for the public start screen & developer dashboard) ──── */
    .k-hero {
      position: relative; overflow: hidden;
      background: linear-gradient(160deg, rgba(52,211,153,.08) 0%, rgba(20,42,34,.6) 60%, rgba(7,17,13,.9) 100%);
      border: 1px solid var(--line); border-radius: var(--r-xl);
      padding: 2.4rem 1.5rem 2rem; margin-bottom: 1.2rem;
      box-shadow: var(--shadow-2);
    }
    .k-hero::before {
      content: ""; position: absolute; inset: -2px;
      background: radial-gradient(400px 200px at 30% 0%, rgba(52,211,153,.18), transparent 70%);
      pointer-events: none;
    }
    .k-hero::after {
      content: ""; position: absolute; right: -120px; top: -120px;
      width: 360px; height: 360px; border-radius: 50%;
      background: radial-gradient(closest-side, rgba(251,191,36,.15), transparent 70%);
      pointer-events: none;
    }

    /* ── MODE CARDS (Public vs Developer selection) ──────────────────────── */
    .k-modes { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
    @media (max-width: 720px) { .k-modes { grid-template-columns: 1fr; } }
    .k-mode-card {
      position: relative; text-align: left; padding: 1.4rem 1.2rem;
      background: linear-gradient(180deg, var(--bg-1), var(--bg-0));
      border: 1px solid var(--line); border-radius: var(--r-lg);
      transition: transform var(--d-2) var(--ease-out), border-color var(--d-2), box-shadow var(--d-2);
      cursor: pointer; width: 100%;
    }
    .k-mode-card:hover { transform: translateY(-3px); border-color: var(--brand); box-shadow: var(--shadow-brand); }
    .k-mode-card .mode-emoji { font-size: 2.2rem; line-height: 1; margin-bottom: .5rem; display: block; }
    .k-mode-card .mode-name { font-family: "Fraunces", serif; font-weight: 700; font-size: 1.25rem; color: var(--ink); }
    .k-mode-card .mode-desc { font-size: .9rem; color: var(--ink-2); margin-top: .25rem; line-height: 1.4; }
    .k-mode-card--primary { border-color: rgba(52,211,153,.45); background: linear-gradient(180deg, rgba(52,211,153,.10), var(--bg-0)); }
    .k-mode-card--primary .mode-name { color: var(--brand); }

    /* ── BUTTONS — wrap Streamlit's <button> via descendant selectors ───── */
    div[data-testid="stButton"] > button,
    div[data-testid="stDownloadButton"] > button {
      font-family: "Inter", sans-serif !important;
      font-size: 1.05rem !important; font-weight: 700 !important;
      letter-spacing: 0.01em;
      padding: 0.85rem 1.4rem !important; border-radius: var(--r-md) !important;
      width: 100% !important; min-height: 48px;
      border: 1px solid var(--line) !important;
      background: linear-gradient(180deg, var(--bg-2), var(--bg-1)) !important;
      color: var(--ink) !important;
      box-shadow: var(--shadow-1) !important;
      transition: transform var(--d-1) var(--ease-out), box-shadow var(--d-1), border-color var(--d-1) !important;
    }
    div[data-testid="stButton"] > button:hover,
    div[data-testid="stDownloadButton"] > button:hover {
      transform: translateY(-1px) !important;
      border-color: var(--brand) !important;
      box-shadow: var(--shadow-2) !important;
      color: var(--ink) !important;
    }
    div[data-testid="stButton"] > button:active,
    div[data-testid="stDownloadButton"] > button:active { transform: translateY(0) !important; }
    div[data-testid="stButton"] > button:focus-visible,
    div[data-testid="stDownloadButton"] > button:focus-visible {
      outline: 2px solid var(--brand) !important; outline-offset: 3px !important;
    }

    /* Primary button — used by setting type="primary" on Streamlit buttons */
    div[data-testid="stButton"] > button[kind="primary"],
    button[kind="primary"] {
      background: linear-gradient(135deg, var(--brand) 0%, var(--brand-2) 100%) !important;
      color: #04201a !important; border: 1px solid transparent !important;
      box-shadow: var(--shadow-brand) !important; font-weight: 800 !important;
    }
    div[data-testid="stButton"] > button[kind="primary"]:hover,
    button[kind="primary"]:hover {
      box-shadow: 0 0 0 1px rgba(52,211,153,.5), 0 12px 40px rgba(52,211,153,.28) !important;
      filter: brightness(1.05) !important;
    }
    /* Disabled — visible but unmistakable */
    div[data-testid="stButton"] > button:disabled,
    div[data-testid="stDownloadButton"] > button:disabled {
      opacity: .35 !important; cursor: not-allowed !important; transform: none !important;
    }

    /* ── RADIO — pill-style mode selector ───────────────────────────────── */
    div[role="radiogroup"] {
      background: var(--bg-1); border: 1px solid var(--line);
      border-radius: var(--r-pill); padding: 4px; gap: 0 !important;
      width: fit-content; margin: 0 auto .8rem;
    }
    div[role="radiogroup"] label {
      padding: .5rem 1.1rem !important; border-radius: var(--r-pill) !important;
      font-weight: 600 !important; font-size: .9rem !important;
      color: var(--ink-2) !important; transition: all var(--d-1) var(--ease-out) !important;
      margin: 0 !important;
    }
    div[role="radiogroup"] label[data-checked="true"],
    div[role="radiogroup"] label:has(input:checked) {
      background: var(--bg-2) !important; color: var(--ink) !important;
      box-shadow: var(--shadow-1) !important;
    }

    /* ── INPUTS ─────────────────────────────────────────────────────────── */
    .stTextInput input, .stTextArea textarea {
      background: var(--bg-3) !important; color: var(--ink) !important;
      border: 1.5px solid var(--line) !important; border-radius: var(--r-md) !important;
      padding: .9rem 1.1rem !important; font-size: 1.15rem !important; font-weight: 500 !important;
      transition: border-color var(--d-1), box-shadow var(--d-1) !important;
    }
    .stTextInput input:focus, .stTextArea textarea:focus {
      border-color: var(--brand) !important;
      box-shadow: 0 0 0 3px rgba(52,211,153,.15) !important;
      outline: none !important;
    }
    .stTextInput input::placeholder { color: var(--ink-3) !important; }
    .stTextInput label, .stTextArea label { color: var(--ink-2) !important; font-weight: 600 !important; }

    /* ── TOGGLES (Streamlit switches used in settings) ──────────────────── */
    .stToggle label p { font-weight: 600 !important; }
    [data-testid="stToggle"] label { color: var(--ink) !important; }

    /* ── METRICS ────────────────────────────────────────────────────────── */
    [data-testid="stMetric"] {
      background: var(--bg-1); border: 1px solid var(--line);
      border-radius: var(--r-md); padding: 1rem 1.1rem !important;
      box-shadow: var(--shadow-1);
    }
    [data-testid="stMetricValue"] { color: var(--brand) !important; font-family: "Fraunces", serif !important; font-weight: 700 !important; }
    [data-testid="stMetricLabel"] { color: var(--ink-2) !important; font-weight: 600 !important; text-transform: uppercase; font-size: .7rem !important; letter-spacing: .12em !important; }

    /* ── DIVIDERS ───────────────────────────────────────────────────────── */
    hr { border-color: var(--line-soft) !important; margin: 1.2rem 0 !important; }

    /* ── INFO / WARNING / ERROR CARDS ──────────────────────────────────── */
    .stAlert { border-radius: var(--r-md) !important; border-width: 1px !important; }
    div[data-testid="stAlert"] { padding: .9rem 1.1rem !important; }

    /* ── THE VERDICT — the emotional peak of the whole experience ───────── */
    .k-verdict {
      position: relative; overflow: hidden;
      text-align: center; padding: 2.4rem 1.5rem 2.2rem;
      border-radius: var(--r-xl);
      background:
        radial-gradient(600px 300px at 50% 0%, rgba(251,191,36,.22), transparent 65%),
        linear-gradient(160deg, rgba(52,211,153,.18) 0%, rgba(20,42,34,.95) 60%);
      border: 1px solid rgba(52,211,153,.45);
      box-shadow: var(--shadow-gold);
      margin: 1rem 0 1.4rem;
    }
    .k-verdict::before {
      content: ""; position: absolute; inset: 0; pointer-events: none;
      background: radial-gradient(400px 100px at 50% 100%, rgba(52,211,153,.25), transparent 70%);
    }
    .k-verdict .v-emoji {
      font-size: clamp(4rem, 10vw, 6rem); line-height: 1;
      display: inline-block; margin-bottom: .4rem;
      filter: drop-shadow(0 8px 24px rgba(0,0,0,.4));
      animation: celebrate .7s var(--ease-spring) both;
    }
    .k-verdict .v-title {
      font-family: "Fraunces", serif; font-weight: 900; font-style: normal;
      font-variation-settings: "opsz" 144;
      font-size: clamp(1.8rem, 4.5vw, 2.6rem);
      letter-spacing: -0.02em; color: var(--ink); margin: 0;
      animation: slideUp .6s var(--ease-out) .1s both;
    }
    .k-verdict .v-title .accent { color: var(--gold); }
    .k-verdict .v-sub {
      color: var(--ink-2); font-size: 1.05rem; margin-top: .5rem;
      animation: slideUp .6s var(--ease-out) .25s both;
    }
    .k-verdict .v-meta {
      display: inline-block; margin-top: 1rem; padding: .35rem .9rem;
      border-radius: var(--r-pill); background: rgba(255,255,255,.06);
      border: 1px solid var(--line); color: var(--ink-2);
      font-size: .8rem; font-weight: 600; letter-spacing: .04em;
      animation: slideUp .6s var(--ease-out) .4s both;
    }

    /* Compact version — used in the developer AI analysis view */
    .k-verdict--compact { padding: 1.6rem 1.2rem 1.4rem; }
    .k-verdict--compact .v-emoji { font-size: 3rem; margin-bottom: .2rem; }
    .k-verdict--compact .v-title { font-size: 1.6rem; }

    /* The "saved" toast — quieter than the verdict, but still warm */
    .k-saved {
      text-align: center; padding: 1.4rem 1rem;
      background: linear-gradient(180deg, rgba(74,222,128,.12), rgba(20,42,34,.6));
      border: 1px solid rgba(74,222,128,.35);
      border-radius: var(--r-lg);
      animation: celebrate .5s var(--ease-spring) both;
    }
    .k-saved .v-title { font-size: 1.4rem; }

    /* ── CAMERA PREVIEW viewfinder ─────────────────────────────────────── */
    .cam-wrap {
      position: relative; border-radius: var(--r-lg); overflow: hidden;
      background: #000; border: 1.5px solid var(--line);
      box-shadow: var(--shadow-2); margin-bottom: .4rem;
    }
    .cam-wrap.is-live { border-color: var(--brand); animation: livePulse 2.4s var(--ease-out) infinite; }
    .cam-live {
      position: absolute; top: 14px; left: 14px; z-index: 10;
      display: inline-flex; align-items: center; gap: 8px;
      background: rgba(7,17,13,.7); backdrop-filter: blur(6px);
      color: var(--coral); font-size: .68rem; font-weight: 800;
      letter-spacing: .22em; padding: 5px 12px;
      border-radius: var(--r-pill); border: 1px solid rgba(251,113,133,.4);
    }
    .cam-live::before {
      content: ""; width: 8px; height: 8px; border-radius: 50%;
      background: var(--coral); box-shadow: 0 0 8px var(--coral);
      animation: pulseDot 1.6s var(--ease-out) infinite;
    }
    .cam-img { width: 100%; display: block; }
    .cam-hint {
      text-align: center; color: var(--ink-3); font-size: .9rem; font-weight: 500;
      padding: 10px 0 6px; letter-spacing: 0.2px;
    }

    /* ── CAMERA PICKER ROWS (used in the radio) ─────────────────────────── */
    .cam-row { display: flex; align-items: center; gap: 10px; }
    .cam-row .cam-icon { font-size: 1.2rem; width: 28px; text-align: center; }
    .cam-row .cam-name { color: var(--ink); font-weight: 600; }
    .cam-row .cam-kind { color: var(--ink-3); font-size: .85rem; }

    /* ── STATUS PILLS — live / reviewing / done ─────────────────────────── */
    .pill {
      display: inline-flex; align-items: center; gap: 6px;
      padding: 4px 12px; border-radius: var(--r-pill);
      font-size: .7rem; font-weight: 700; text-transform: uppercase; letter-spacing: .12em;
    }
    .pill--live { background: rgba(251,113,133,.15); color: var(--coral); border: 1px solid rgba(251,113,133,.3); }
    .pill--ready { background: rgba(74,222,128,.12); color: var(--mint); border: 1px solid rgba(74,222,128,.3); }
    .pill--review { background: rgba(251,191,36,.12); color: var(--gold); border: 1px solid rgba(251,191,36,.3); }
    .pill--agree { background: rgba(74,222,128,.12); color: var(--mint); }
    .pill--disagree { background: rgba(251,191,36,.12); color: var(--gold); }

    /* ── FRAME GRID — used in show-analysis & review queue ──────────────── */
    .frame-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; }
    @media (max-width: 720px) { .frame-grid { grid-template-columns: repeat(2, 1fr); } }
    .frame-cell {
      position: relative; border-radius: var(--r-md); overflow: hidden;
      border: 1px solid var(--line); background: var(--bg-1);
      transition: transform var(--d-2) var(--ease-out);
    }
    .frame-cell:hover { transform: scale(1.02); border-color: var(--brand); }
    .frame-cell img { width: 100%; display: block; }
    .frame-cell .frame-cap {
      position: absolute; left: 0; right: 0; bottom: 0;
      background: linear-gradient(180deg, transparent, rgba(0,0,0,.85));
      color: var(--ink); font-size: .72rem; font-weight: 600;
      padding: 14px 8px 6px; text-align: center; letter-spacing: .04em;
    }
    .frame-cell .frame-cap .num { color: var(--brand); }

    /* ── AI per-frame row: raw | edge with agree/disagree marker ────────── */
    .ai-pair { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 10px; }
    @media (max-width: 720px) { .ai-pair { grid-template-columns: 1fr; } }
    .ai-card {
      background: var(--bg-1); border: 1px solid var(--line);
      border-radius: var(--r-md); padding: 10px;
    }
    .ai-card .ai-label { display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; }
    .ai-card .ai-label .ai-name { font-size: .75rem; font-weight: 700; text-transform: uppercase; letter-spacing: .14em; color: var(--ink-2); }
    .ai-card .ai-label .ai-pred { font-size: .8rem; font-weight: 600; color: var(--ink); }
    .ai-card img { width: 100%; border-radius: 8px; display: block; }
    .ai-card .ai-conf { font-family: "JetBrains Mono", monospace; font-size: .75rem; color: var(--brand); margin-top: 4px; }
    .ai-card .ai-conf--none { color: var(--ink-3); }

    /* ── PROGRESS BAR — when recording, when processing ─────────────────── */
    .stProgress > div > div > div > div { background: linear-gradient(90deg, var(--brand), var(--gold)) !important; border-radius: var(--r-pill) !important; }
    .stProgress > div > div > div { background: var(--bg-2) !important; border-radius: var(--r-pill) !important; }

    /* ── CHART — frame sharpness line in show-analysis ─────────────────── */
    [data-testid="stLineChart"] svg, [data-testid="stBarChart"] svg { filter: drop-shadow(0 4px 12px rgba(0,0,0,.3)); }

    /* ── DATASET BALANCE PROGRESS — color coded by health ───────────────── */
    .k-balance { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
    @media (max-width: 720px) { .k-balance { grid-template-columns: 1fr; } }
    .k-balance .b-card {
      background: var(--bg-1); border: 1px solid var(--line);
      border-radius: var(--r-md); padding: 1rem 1.1rem;
    }
    .k-balance .b-name { font-family: "Fraunces", serif; font-weight: 700; font-size: 1.05rem; }
    .k-balance .b-count { font-family: "Fraunces", serif; font-weight: 900; font-size: 2.2rem; color: var(--brand); line-height: 1; margin: .3rem 0 .7rem; }
    .k-balance .b-bar { height: 8px; background: var(--bg-2); border-radius: var(--r-pill); overflow: hidden; }
    .k-balance .b-bar > div { height: 100%; background: linear-gradient(90deg, var(--brand), var(--gold)); border-radius: var(--r-pill); transition: width .8s var(--ease-out); }
    .k-balance .b-goal { font-size: .75rem; color: var(--ink-3); margin-top: .4rem; }

    /* ── NEXT-UP suggestion card on dashboard ───────────────────────────── */
    .k-next {
      display: flex; align-items: center; gap: 14px;
      background: linear-gradient(135deg, rgba(251,191,36,.10), rgba(20,42,34,.7));
      border: 1px solid rgba(251,191,36,.3);
      border-radius: var(--r-lg); padding: 1rem 1.2rem;
    }
    .k-next .n-emoji { font-size: 2rem; }
    .k-next .n-text { flex: 1; }
    .k-next .n-title { font-family: "Fraunces", serif; font-weight: 700; font-size: 1.05rem; color: var(--gold); }
    .k-next .n-desc { color: var(--ink-2); font-size: .9rem; margin-top: .15rem; }

    /* ── FOOTER micro-type ─────────────────────────────────────────────── */
    .k-caption { color: var(--ink-3); font-size: .85rem; text-align: center; padding: .4rem 0; }
    .k-caption strong { color: var(--ink-2); font-weight: 600; }
    .k-stat-row { display: flex; justify-content: center; gap: 1.5rem; flex-wrap: wrap; color: var(--ink-3); font-size: .85rem; }
    .k-stat-row .stat { display: inline-flex; align-items: center; gap: 4px; }
    .k-stat-row .stat strong { color: var(--ink); font-weight: 700; }

    /* ── CONFETTI BURST — hidden confetti dots for the verdict ──────────── */
    .confetti { position: absolute; inset: 0; pointer-events: none; overflow: hidden; }
    .confetti i {
      position: absolute; top: 50%; left: 50%;
      width: 8px; height: 12px; border-radius: 2px;
      opacity: 0; transform: translate(-50%, -50%);
      animation: confettiBurst 1.4s var(--ease-out) forwards;
    }

    /* ── ANIMATIONS ─────────────────────────────────────────────────────── */
    @keyframes celebrate {
      0%   { transform: scale(.4) rotate(-4deg); opacity: 0; }
      55%  { transform: scale(1.12) rotate(2deg); opacity: 1; }
      100% { transform: scale(1) rotate(0); opacity: 1; }
    }
    @keyframes slideUp {
      0%   { transform: translateY(14px); opacity: 0; }
      100% { transform: translateY(0); opacity: 1; }
    }
    @keyframes livePulse {
      0%, 100% { box-shadow: 0 0 0 0 rgba(52,211,153,.45), 0 8px 24px rgba(0,0,0,.45); }
      50%      { box-shadow: 0 0 0 10px rgba(52,211,153,0), 0 8px 24px rgba(0,0,0,.45); }
    }
    @keyframes pulseDot {
      0%, 100% { opacity: 1; transform: scale(1); }
      50%      { opacity: .5; transform: scale(.75); }
    }
    @keyframes fadeIn { 0% { opacity: 0; } 100% { opacity: 1; } }
    @keyframes shimmer { 0% { background-position: -200% 0; } 100% { background-position: 200% 0; } }
    @keyframes confettiBurst {
      0%   { opacity: 1; transform: translate(-50%, -50%) rotate(0); }
      100% { opacity: 0; transform: translate(calc(-50% + var(--cx, 0px)), calc(-50% + var(--cy, 0px))) rotate(var(--cr, 360deg)); }
    }

    /* Accessibility: respect reduced-motion */
    @media (prefers-reduced-motion: reduce) {
      *, *::before, *::after {
        animation-duration: .01ms !important;
        animation-iteration-count: 1 !important;
        transition-duration: .01ms !important;
      }
    }

    /* ── STREAMLIT UTILITY OVERRIDES ────────────────────────────────────── */
    /* Hide the small "Press Enter to apply" form helper text */
    .stTextInput small, .stTextArea small { display: none; }
    /* Make the file uploader look like a card (if used) */
    [data-testid="stFileUploaderDropzone"] {
      background: var(--bg-1) !important; border: 1.5px dashed var(--line) !important;
      border-radius: var(--r-md) !important;
    }
    </style>
    """, unsafe_allow_html=True)


# ─── Screens ──────────────────────────────────────────────────────────────────

def release_preview_capture() -> None:
    """Close the persistent preview capture, if any. Safe to call anytime."""
    watcher = st.session_state.pop("_throw_watcher", None)
    if watcher is not None:
        watcher.stop()   # must stop reading before the camera is closed
    cap = st.session_state.pop("_preview_cap", None)
    st.session_state.pop("_preview_cap_key", None)
    if cap is not None:
        try:
            cap.release()
        except Exception:
            pass


def _get_preview_capture(cam: dict):
    """
    Return a persistent, already-open VideoCapture for `cam`, opening one only
    when the camera changed or the old handle died. Opening an AVFoundation
    session takes 200-500 ms — doing it on every 250 ms preview tick (the old
    behavior) is what caused the built-in camera to error, flicker, and glitch.
    """
    key = camera_key(cam)
    cap = st.session_state.get("_preview_cap")
    if cap is not None and st.session_state.get("_preview_cap_key") == key:
        if cap.isOpened():
            return cap
    release_preview_capture()
    try:
        cap = cv2.VideoCapture(cam["index"], _CV2_BACKEND)
    except Exception:
        return None
    if not cap.isOpened():
        try:
            cap.release()
        except Exception:
            pass
        return None
    st.session_state._preview_cap = cap
    st.session_state._preview_cap_key = key
    return cap


def _throw_watcher_for(cap):
    """The background throw watcher reading `cap`, started (or restarted) as needed."""
    tracker = st.session_state.get("_throw_tracker")
    if tracker is None:
        tracker = st.session_state["_throw_tracker"] = ThrowTracker(load_throw_model())
    watcher = st.session_state.get("_throw_watcher")
    if (watcher is None or not watcher.is_alive() or watcher.failed
            or watcher.cap is not cap or watcher.tracker is not tracker):
        if watcher is not None:
            watcher.stop()
        watcher = st.session_state["_throw_watcher"] = ThrowWatcher(cap, tracker, transform=straighten)
        watcher.start()
    return watcher


def _throws_html(tracker) -> str:
    """One line under the live picture: the last throw and the running count."""
    if tracker.in_throw:
        last = "Watching a throw…"
    elif tracker.throws:
        t = tracker.throws[-1]
        last = (f"Last throw: <strong>{_KIND_EMOJI.get(t['material'], '❔')} {t['material']}"
                f"</strong> {t['confidence'] * 100:.0f}%")
    else:
        return "Throw something in — I'll name it as it falls"
    tally = tracker.tally()
    counts = " · ".join(f"{k} ×{tally[k]}" for k in (*TRASH_KINDS, "unsure") if tally[k])
    return f"{last}<br/>Thrown so far: {counts}" if counts else last


@st.fragment(run_every=0.25)
def _camera_preview(cam: dict, detect: bool = False) -> None:
    """Rerenders only this block every 250 ms — nothing else on the page flickers.
    With detect=True the trash-can detector runs on each preview frame and its
    boxes are drawn on the live picture."""
    try:
        cap = _get_preview_capture(cam)
        if cap is None:
            if camera_authorization_status() in ("denied", "undetermined"):
                st.error(
                    "macOS hasn't granted camera access to this app. Approve "
                    "the permission prompt, or open System Settings → "
                    "Privacy & Security → Camera and allow Terminal, "
                    "then relaunch the kiosk."
                )
            else:
                st.error(f"Cannot open {cam['name']} — press Refresh camera list.")
            return
        watcher = None
        if detect and THROW_MODEL_PATH.exists():
            try:
                watcher = _throw_watcher_for(cap)
            except Exception:
                watcher = None   # throw model trouble: fall back to the plain preview
        if watcher is not None:
            frame = watcher.latest()
            if frame is None and not watcher.failed:
                time.sleep(0.15)   # first tick: give the camera a moment
                frame = watcher.latest()
            ret = frame is not None
        else:
            ret, frame = cap.read()
            if ret and frame is not None:
                frame = straighten(frame)
    except Exception as exc:
        release_preview_capture()
        st.error(f"Camera error: {exc}")
        return

    if not ret or frame is None:
        # Device stopped delivering (unplugged, sleep/wake, iPhone walked away).
        # Drop the handle so the next tick reopens fresh instead of looping dead.
        release_preview_capture()
        st.warning(f"{cam['name']} stopped sending frames — reconnecting…")
        return

    hint = 'Aim at the bin — press <strong style="color:var(--brand);">SCAN</strong> when ready'
    if detect and TRASH_MODEL_PATH.exists():
        try:
            detections, frame = detect_trash(load_trash_model(), frame)
            kinds = [k for k in TRASH_KINDS if any(d["kind"] == k for d in detections)]
            seen  = " · ".join(
                f"{_KIND_EMOJI[k]} {k} ×{sum(d['kind'] == k for d in detections)}" for k in kinds
            )
            hint = f"Seeing now: <strong>{seen}</strong>" if kinds else "Seeing now: nothing in the can"
        except Exception:
            pass  # a model hiccup must never take the camera preview down
        if watcher is not None:
            hint += "<br/>" + _throws_html(watcher.tracker)

    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    b64 = base64.b64encode(buf).decode()
    st.markdown(
        f"""
        <div class="cam-wrap is-live">
            <div class="cam-live">LIVE</div>
            <img class="cam-img" src="data:image/jpeg;base64,{b64}"/>
            <div class="cam-hint">{hint}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _read_uploaded_video(uploaded_file) -> tuple[list[np.ndarray], list[float], bool]:
    """Decode an uploaded video into the same frame buffers used by camera capture."""
    suffix = Path(uploaded_file.name).suffix.lower() or ".mp4"
    temp_path = None
    frames: list[np.ndarray] = []
    blurs: list[float] = []
    truncated = False
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_file.getbuffer())
            temp_path = tmp.name
        cap = cv2.VideoCapture(temp_path)
        if not cap.isOpened():
            return [], [], False
        while len(frames) < MAX_UPLOAD_FRAMES:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            frames.append(frame.copy())
            blurs.append(blur_score(frame))
        truncated = len(frames) >= MAX_UPLOAD_FRAMES and cap.grab()
        cap.release()
    finally:
        if temp_path:
            try:
                os.unlink(temp_path)
            except OSError:
                pass
    return frames, blurs, truncated


def screen_ready_upload() -> None:
    """Training input path for prerecorded videos."""
    st.markdown(
        '<div class="k-caption">Upload a short throw video to run the same training analysis without a camera.</div>',
        unsafe_allow_html=True,
    )
    uploaded = st.file_uploader(
        "Upload throw video",
        type=["mp4", "mov", "m4v", "avi", "mkv"],
        key="training_video_upload",
        help="Short videos work best. The first 600 frames are analyzed.",
    )
    if uploaded is None:
        st.info("Choose a video file to continue.")
        return

    st.video(uploaded)
    if st.button("🎬  PROCESS UPLOADED VIDEO", type="primary", use_container_width=True, key="process_training_upload"):
        with st.spinner("Reading video frames…"):
            frames, blurs, truncated = _read_uploaded_video(uploaded)
        if not frames:
            st.error("That video could not be opened. Try an MP4, MOV, M4V, AVI, or MKV file.")
            return
        if truncated:
            st.warning(f"The video was longer than the {MAX_UPLOAD_FRAMES}-frame limit, so only its first frames were analyzed.")
        st.session_state.entry_number = get_next_entry_number()
        st.session_state.session_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        st.session_state.captured_frames = frames
        st.session_state.blur_scores = blurs
        st.session_state.edge_frames = []
        st.session_state.display_indices = []
        st.session_state.session_dir = ""
        set_state("PROCESSING")
        st.rerun()


def screen_ready() -> None:
    if "kiosk_mode" not in st.session_state:
        st.session_state.kiosk_mode = "train"

    _, mode_col, _ = st.columns([1, 2, 1])
    with mode_col:
        mode_labels = {"train": "🎓 Training", "live_test": "🧠 Live AI Test"}
        keys        = list(mode_labels.keys())
        chosen = st.radio(
            "Mode", options=keys, format_func=lambda k: mode_labels[k],
            horizontal=True, label_visibility="collapsed",
            index=keys.index(st.session_state.kiosk_mode), key="mode_radio",
        )
        st.session_state.kiosk_mode = chosen

        models_ready = True
        if st.session_state.kiosk_mode == "live_test":
            missing_models = live_test_models_available()
            if missing_models:
                models_ready = False
                st.error(
                    "Live AI Test Mode needs model file(s) that are missing "
                    f"from {MODELS_DIR.name}/: {', '.join(missing_models)}"
                )

    input_source = "camera"
    if st.session_state.kiosk_mode == "train":
        input_source = st.radio(
            "Training input",
            options=["camera", "upload"],
            format_func=lambda value: "📷 Live camera" if value == "camera" else "Upload video",
            horizontal=True,
            key="training_input_source",
        )

    if input_source == "upload":
        hero_title(eyebrow="DEVELOPER CONSOLE")
        st.markdown(
            '<div class="k-sub">Upload a recorded throw for training</div>',
            unsafe_allow_html=True,
        )
        screen_ready_upload()
        return

    hero_title(eyebrow="DEVELOPER CONSOLE")
    st.markdown(
        '<div class="k-sub">Pick a mode · choose a camera · press capture when ready</div>',
        unsafe_allow_html=True,
    )

    try:
        conn  = _db()
        total = conn.execute("SELECT COUNT(*) FROM items").fetchone()[0]
        conn.close()
    except Exception:
        total = 0

    if total > 0:
        st.markdown(
            f'<div class="k-caption">'
            f'<strong>{total}</strong> entries collected today</div>',
            unsafe_allow_html=True,
        )

    stats = get_full_stats_breakdown()
    pending = len(get_review_queue())
    stat_row(
        Training=stats["training"],
        Developer=stats["developer"],
        Public=stats["public"],
        Total=stats["total"],
    )
    if pending:
        st.markdown(
            f'<div class="k-caption" style="margin-top:.4rem;">'
            f'⚠ <strong style="color:var(--gold);">{pending}</strong> throw(s) in the review queue</div>',
            unsafe_allow_html=True,
        )

    _, nav_col, _ = st.columns([1, 2, 1])
    with nav_col:
        n1, n2 = st.columns(2)
        with n1:
            if st.button(
                "⚙ Public Mode Settings",
                use_container_width=True,
                key="nav_public_settings",
            ):
                set_state("PUBLIC_SETTINGS")
                st.rerun()
        with n2:
            if st.button(
                f"🔍 Review Queue ({pending})",
                use_container_width=True,
                key="nav_review_queue",
            ):
                set_state("REVIEW_QUEUE")
                st.rerun()

    st.divider()

    # ── Camera selector ───────────────────────────────────────────────────
    _, cam_col, _ = st.columns([1, 2, 1])
    with cam_col:
        if "cameras" not in st.session_state:
            with st.spinner("Scanning for cameras…"):
                st.session_state.cameras = discover_cameras()
            # Restore the camera chosen before the last restart, if it's here
            if "selected_camera" not in st.session_state:
                saved = load_camera_selection_from_disk()
                if saved:
                    st.session_state.selected_camera = saved
                    if resolve_selected_camera(st.session_state.cameras) is None:
                        st.session_state.pop("selected_camera")
        if st.button(
            "🔄  Refresh camera list",
            use_container_width=True,
            key="cam_refresh",
        ):
            release_preview_capture()
            with st.spinner("Scanning for cameras…"):
                st.session_state.cameras = discover_cameras()
                # Cross-check against a fresh process: cameras plugged in after
                # this server started are invisible to it (macOS snapshots the
                # AVFoundation device list per process) — detect and say so
                # instead of silently showing an incomplete list.
                st.session_state.camera_staleness = detect_camera_staleness(
                    st.session_state.cameras
                )

        cameras: list[dict] = st.session_state.cameras

        missing, ghosts = st.session_state.get("camera_staleness", ([], []))
        if missing or ghosts:
            if missing:
                st.warning(
                    f"**New camera detected: {', '.join(missing)}** — macOS "
                    "only shows cameras connected after launch to a freshly "
                    "started kiosk. Press the button below to restart "
                    "(takes ~5 seconds, the page reconnects by itself)."
                )
            if ghosts:
                st.warning(
                    f"**No longer connected: {', '.join(ghosts)}** — restart "
                    "the camera system to clear it from the list."
                )
            if st.button(
                "🔁  Restart camera system",
                use_container_width=True,
                type="primary",
                key="cam_restart",
            ):
                release_preview_capture()
                os._exit(KIOSK_RESTART_EXIT_CODE)  # run_kiosk.sh relaunches us

        if not cameras:
            if camera_authorization_status() == "denied":
                st.error(
                    "macOS is blocking camera access. Open System Settings → "
                    "Privacy & Security → Camera, allow Terminal, then "
                    "relaunch the kiosk."
                )
            else:
                st.error(
                    "No cameras detected — connect a camera and press "
                    "Refresh camera list."
                )
            return

        selected = resolve_selected_camera(cameras)
        if selected is None and st.session_state.get("selected_camera"):
            # The user's chosen camera is gone (unplugged / iPhone left).
            # Never substitute another device behind their back.
            st.error("Selected camera unavailable. Please choose another camera.")
        elif selected is None:
            selected = pick_default_camera(cameras)  # first boot only

        def _camera_label(i: int) -> str:
            cam = cameras[i]
            icon, kind_label = CAMERA_KIND_META[cam["kind"]]
            return f"{icon}  {cam['name']}  —  {kind_label}"

        # Key the radio to the camera-list identity: when devices come or go,
        # a fresh widget is created and re-initialized from the *resolved*
        # selection, so a stale position can never map to the wrong device.
        radio_key = "cam_radio_" + "|".join(camera_key(c) for c in cameras)
        default_pos = (
            next(
                (i for i, c in enumerate(cameras)
                 if camera_key(c) == camera_key(selected)),
                None,
            )
            if selected is not None else None
        )
        chosen_pos = st.radio(
            "📷  Camera Source",
            options=range(len(cameras)),
            format_func=_camera_label,
            index=default_pos,
            key=radio_key,
        )
        if chosen_pos is not None:
            cam = cameras[chosen_pos]
            new_sel = {
                "name":      cam["name"],
                "unique_id": cam["unique_id"],
                "index":     cam["index"],
                "kind":      cam["kind"],
            }
            if st.session_state.get("selected_camera") != new_sel:
                save_camera_selection_to_disk(new_sel)
            st.session_state.selected_camera = new_sel

    # ── Live camera preview (only this fragment refreshes — nothing else moves) ─
    active_cam = resolve_selected_camera(cameras)
    if active_cam is not None:
        _, prev_col, _ = st.columns([1, 2, 1])
        with prev_col:
            _camera_preview(
                active_cam,
                detect=st.session_state.kiosk_mode == "live_test" and models_ready,
            )

    st.divider()

    _, col, _ = st.columns([1, 2, 1])
    with col:
        if active_cam is None:
            st.markdown(
                '<div class="k-caption">⬆ Choose a camera above to enable capture</div>',
                unsafe_allow_html=True,
            )
        if st.button(
            "🎬  CAPTURE THROW",
            use_container_width=True,
            type="primary",
            key="dev_capture",
            disabled=active_cam is None or not models_ready,
        ):
            release_preview_capture()
            entry_num = (
                get_next_live_entry_number()
                if st.session_state.kiosk_mode == "live_test"
                else get_next_entry_number()
            )
            st.session_state.entry_number    = entry_num
            st.session_state.session_id      = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            st.session_state.captured_frames = []
            st.session_state.blur_scores     = []
            st.session_state.edge_frames     = []
            st.session_state.display_indices = []
            st.session_state.session_dir     = ""
            set_state("RECORDING")
            st.rerun()


def screen_recording() -> None:
    st.markdown(
        '<div class="k-eyebrow">CAPTURING</div>'
        '<div class="k-title">⏺  Recording</div>'
        '<div class="k-sub">Throw the item into the bin — capturing for 4 seconds</div>',
        unsafe_allow_html=True,
    )

    preview   = st.empty()
    status_ph = st.empty()
    prog_bar  = st.progress(0)

    # Open the camera the user selected on the READY screen. The preview handle
    # must be closed first (same physical device), and the selection is
    # re-resolved by identity against a fresh scan — indices can shift when
    # devices connect/disconnect between screens.
    release_preview_capture()
    sel = st.session_state.get("selected_camera")
    if not sel:
        st.error("No camera selected — go back and choose a camera.")
        _, col, _ = st.columns([1, 2, 1])
        with col:
            if st.button("← Back", use_container_width=True):
                set_state("READY"); st.rerun()
        return

    fresh = resolve_selected_camera(discover_cameras())
    if fresh is not None:
        sel = {
            "name":      fresh["name"],
            "unique_id": fresh["unique_id"],
            "index":     fresh["index"],
            "kind":      fresh["kind"],
        }
        st.session_state.selected_camera = sel

    camera_index = sel["index"]
    try:
        cap = cv2.VideoCapture(camera_index, _CV2_BACKEND)
    except Exception as exc:
        st.error(f"Failed to open {sel['name']}: {exc}")
        _, col, _ = st.columns([1, 2, 1])
        with col:
            if st.button("← Back", use_container_width=True):
                set_state("READY"); st.rerun()
        return

    if not cap.isOpened():
        cap.release()
        st.error(
            f"{sel['name']} didn't open. "
            "Go back and select a different camera or press Refresh camera list."
        )
        _, col, _ = st.columns([1, 2, 1])
        with col:
            if st.button("← Back", use_container_width=True):
                set_state("READY"); st.rerun()
        return

    cam_icon, cam_kind_label = CAMERA_KIND_META[sel["kind"]]
    st.markdown(
        f'<div class="k-caption">{cam_icon} {sel["name"]} · {cam_kind_label}</div>',
        unsafe_allow_html=True,
    )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    frames: list[np.ndarray] = []
    blurs:  list[float]      = []
    start = time.time()

    try:
        while True:
            elapsed = time.time() - start
            if elapsed >= CAPTURE_SECS:
                break
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            frame = straighten(frame)
            frames.append(frame.copy())
            blurs.append(blur_score(frame))
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            preview.image(rgb, use_container_width=True)
            prog_bar.progress(min(elapsed / CAPTURE_SECS, 1.0))
            status_ph.markdown(
                f'<div style="text-align:center;margin-top:.4rem;">'
                f'<span class="k-mono" style="color:var(--brand);font-size:1.4rem;font-weight:700;">'
                f'{CAPTURE_SECS - elapsed:.1f}s</span>'
                f'<span class="k-caption" style="display:inline;margin-left:.6rem;">'
                f'· {len(frames)} frames captured</span></div>',
                unsafe_allow_html=True,
            )
    finally:
        cap.release()

    st.session_state.captured_frames = frames
    st.session_state.blur_scores     = blurs
    set_state("PROCESSING")
    st.rerun()


def screen_processing() -> None:
    st.markdown(
        '<div class="k-eyebrow">STEP 2 OF 3</div>'
        '<div class="k-title">🔍  Analyzing</div>'
        '<div class="k-sub">Extracting edges and measuring sharpness on every frame…</div>',
        unsafe_allow_html=True,
    )

    frames = st.session_state.get("captured_frames", [])
    blurs  = st.session_state.get("blur_scores",     [])

    if not frames:
        st.error("No frames captured — please try again.")
        _, col, _ = st.columns([1, 2, 1])
        with col:
            if st.button("← Back", use_container_width=True):
                set_state("READY"); st.rerun()
        return

    # Guarantee blurs and frames are the same length
    while len(blurs) < len(frames):
        blurs.append(0.0)
    blurs = blurs[: len(frames)]

    kiosk_mode = st.session_state.get("kiosk_mode", "train")
    app_mode   = st.session_state.get("app_mode")
    # Public throws never set kiosk_mode (Public has no mode radio) — they
    # flow through the exact same keyframes-only pipeline Live AI Test Mode
    # uses via this OR, without kiosk_mode meaning two different things.
    is_live_pipeline = kiosk_mode == "live_test" or app_mode == "public"

    bar              = st.progress(0, text="Processing…")
    edge_frames:      list[np.ndarray] = []
    annotated_frames: list[np.ndarray] = []

    for i, frame in enumerate(frames):
        ef = edge_overlay(frame)
        edge_frames.append(ef)
        # Annotated frames feed the Training SHOW_ANALYSIS grid only; the AI
        # screen draws its own model overlays, so skip the work in live mode.
        if not is_live_pipeline:
            af = annotate_frame(ef.copy(), blurs[i], i, len(frames))
            annotated_frames.append(af)
        bar.progress((i + 1) / len(frames), text=f"Frame {i+1} / {len(frames)}")

    display_indices = pick_display_frames(len(frames))

    if is_live_pipeline:
        entry_number = st.session_state.get("entry_number", get_next_live_entry_number())
        session_dir  = make_live_session_folder(entry_number)

        bar.progress(0.95, text="Saving keyframes and video…")
        save_live_keyframes(session_dir, frames, edge_frames, display_indices)
        write_throw_video(session_dir, frames)

        st.session_state.edge_frames      = edge_frames
        st.session_state.display_indices  = display_indices
        st.session_state.session_dir      = str(session_dir)
        st.session_state.blur_scores      = blurs  # store aligned version

        bar.progress(1.0, text="Done!")
        time.sleep(0.3)
        set_state("AI_ANALYSIS")
        st.rerun()
        return

    entry_number = st.session_state.get("entry_number", get_next_entry_number())
    session_dir  = make_session_folder(entry_number)

    bar.progress(0.95, text="Saving frames and video…")
    save_all_frames(session_dir, frames, edge_frames)

    st.session_state.edge_frames      = edge_frames
    st.session_state.annotated_frames = annotated_frames
    st.session_state.display_indices  = display_indices
    st.session_state.session_dir      = str(session_dir)
    st.session_state.blur_scores      = blurs  # store aligned version

    bar.progress(1.0, text="Done!")
    time.sleep(0.3)
    set_state("SHOW_ANALYSIS")
    st.rerun()


def run_trash_inference(
    frames: list, d_idx: list[int], entry_number: int,
) -> tuple[list[dict], list[dict]]:
    """Runs the trash-can detector on every keyframe of one scan. Shared by
    Developer's screen_ai_analysis() and Public's screen_public_result() —
    identical inference, different display. Returns (per_frame_results,
    prediction_rows); prediction_rows has one row per detected item, or one
    row with predicted_class None for a keyframe where nothing was found."""
    model = load_trash_model()

    per_frame_results: list[dict] = []
    prediction_rows:  list[dict]  = []

    for idx in d_idx:
        detections, annotated = detect_trash(model, frames[idx])
        for det in detections or [{"kind": None, "confidence": 0.0}]:
            prediction_rows.append({
                "entry_number": entry_number, "frame_index": idx,
                "model": TRASH_MODEL_NAME, "predicted_class": det["kind"],
                "confidence": det["confidence"],
            })
        per_frame_results.append({"idx": idx, "detections": detections, "annot": annotated})

    return per_frame_results, prediction_rows


def analyse_scan(frames: list, d_idx: list[int], entry_number: int,
                 session_dir: Path, session_id: str, source: str) -> tuple[list[dict], dict]:
    """Runs inference for one scan and persists everything about it (CSV,
    info.json, both DB tables). Returns (per_frame_results, summary)."""
    per_frame_results, prediction_rows = run_trash_inference(frames, d_idx, entry_number)
    per_frame_detections = [r["detections"] for r in per_frame_results]
    summary = summarize_can(per_frame_detections)
    label   = can_label(summary)
    confidence, detection_rate, needs_review, review_reason = compute_review_flag(per_frame_detections)
    frames_with_items = sum(1 for dets in per_frame_detections if dets)

    # Persist now — staff_verified starts "unverified" and is updated on tap
    save_live_predictions_csv(session_dir, prediction_rows)
    save_live_info_json(session_dir, entry_number, label, confidence, summary, "unverified", session_id)
    save_live_session(
        entry_number, label, confidence, frames_with_items, 0, session_dir.name,
        source=source, raw_avg_confidence=confidence, edge_avg_confidence=0.0,
        hitl_confidence=confidence, detection_rate=detection_rate,
        needs_review=needs_review, review_reason=review_reason,
    )
    save_live_predictions(entry_number, prediction_rows)
    return per_frame_results, summary


def live_test_models_available() -> list[str]:
    """Returns missing .pt filenames, empty list if the detector is present."""
    return [] if TRASH_MODEL_PATH.exists() else [TRASH_MODEL_PATH.name]


def _kinds_sentence(summary: dict) -> str:
    """'PET Plastic ×6, Aluminum ×3' for the kinds present."""
    return ", ".join(f"{k} ×{summary[k]['count']}" for k in TRASH_KINDS if summary[k]["present"])


def screen_ai_analysis() -> None:
    """Live AI Test Mode only — runs the trash-can detector on the keyframes and shows
    what the AI thinks is in the can. Nothing here is added to the training dataset."""
    st.markdown(
        '<div class="k-eyebrow">LIVE AI TEST</div>'
        '<div class="k-title">🧠  AI analysis</div>',
        unsafe_allow_html=True,
    )

    frames          = st.session_state.get("captured_frames", [])
    d_idx           = st.session_state.get("display_indices", [])
    session_dir_str = st.session_state.get("session_dir",     "")
    entry_number    = st.session_state.get("entry_number",    None)
    session_id      = st.session_state.get("session_id",      "")

    if not entry_number or not session_dir_str or not frames or not d_idx:
        st.warning("Session expired — starting over.")
        time.sleep(1.5)
        set_state("READY"); st.rerun(); return

    session_dir = Path(session_dir_str)

    # Run inference once per scan; cache results in session_state so button
    # clicks (which trigger reruns) don't re-run the model.
    if st.session_state.get("_ai_results_entry") != entry_number:
        per_frame_results, summary = analyse_scan(
            frames, d_idx, entry_number, session_dir, session_id, source="developer",
        )
        st.session_state._ai_results_entry = entry_number
        st.session_state._ai_per_frame     = per_frame_results
        st.session_state._ai_summary       = summary
        st.session_state._ai_winner        = can_label(summary)

    per_frame_results = st.session_state._ai_per_frame
    summary           = st.session_state._ai_summary
    winner            = st.session_state._ai_winner

    # ── Verdict card (compact, staff-facing) ───────────────────────────────
    section_title("Verdict")
    if winner is None:
        verdict_card(
            emoji="🫙",
            title_html="The can looks <span class='accent'>empty</span>",
            sub="No items were detected in any keyframe.",
            meta="Nothing detected",
            compact=True,
            confetti=False,
        )
    else:
        verdict_card(
            emoji="🗑️",
            title_html=f"In the can: <span class='accent'>{winner}</span>",
            sub=f"Items visible: {_kinds_sentence(summary)}",
            meta=" · ".join(
                f"{k} in {summary[k]['frames']}/{len(per_frame_results)} frames "
                f"({summary[k]['confidence'] * 100:.0f}%)"
                for k in TRASH_KINDS if summary[k]["frames"]
            ),
            compact=True,
        )

    # ── Frame-by-frame detections ──────────────────────────────────────────
    section_title("Frame-by-frame detections")
    cards = []
    for res in per_frame_results:
        dets  = res["detections"]
        label = ", ".join(
            f"{k} ×{sum(d['kind'] == k for d in dets)}"
            for k in TRASH_KINDS if any(d["kind"] == k for d in dets)
        ) or "no detection"
        top        = max((d["confidence"] for d in dets), default=0.0)
        conf_class = "ai-conf" if dets else "ai-conf ai-conf--none"
        cards.append(
            f'<div class="ai-card">'
            f'<div class="ai-label"><span class="ai-name">Frame {res["idx"]}</span>'
            f'<span class="ai-pred">{label}</span></div>'
            f'<img src="data:image/jpeg;base64,{_b64_jpeg(res["annot"])}"/>'
            f'<div class="{conf_class}">{len(dets)} item(s) · top confidence {top * 100:.0f}%</div>'
            f'</div>'
        )
    for i in range(0, len(cards), 2):
        st.markdown(f'<div class="ai-pair">{"".join(cards[i:i + 2])}</div>', unsafe_allow_html=True)

    # ── Optional correctness tap (staff-only, one tap) ─────────────────────
    st.divider()
    already_verified = st.session_state.get(f"_verified_{entry_number}", False)
    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button(
            "✅  AI was right",
            use_container_width=True,
            key=f"verify_right_{entry_number}",
            disabled=already_verified,
        ):
            update_live_verification(entry_number, "correct")
            update_live_info_verification(session_dir, "correct")
            st.session_state[f"_verified_{entry_number}"] = True
            st.rerun()
    with c2:
        if st.button(
            "❌  AI was wrong",
            use_container_width=True,
            key=f"verify_wrong_{entry_number}",
            disabled=already_verified,
        ):
            update_live_verification(entry_number, "wrong")
            update_live_info_verification(session_dir, "wrong")
            st.session_state[f"_verified_{entry_number}"] = True
            st.rerun()
    with c3:
        if st.button(
            "Skip",
            use_container_width=True,
            key=f"verify_skip_{entry_number}",
            disabled=already_verified,
        ):
            st.session_state[f"_verified_{entry_number}"] = True
            st.rerun()

    correct, wrong, skipped = get_live_accuracy_tally_today()
    confirmed = correct + wrong
    if confirmed:
        acc_caption = (
            f"Live accuracy today: <strong>{correct}/{confirmed}</strong> "
            f"confirmed correct ({skipped} skipped)"
        )
    else:
        acc_caption = f"Live accuracy today: no confirmations yet ({skipped} skipped)"
    st.markdown(f'<div class="k-caption">{acc_caption}</div>', unsafe_allow_html=True)

    # ── Download ──────────────────────────────────────────────────────────
    st.divider()
    if session_dir.exists():
        _, dl_col, _ = st.columns([1, 2, 1])
        with dl_col:
            zip_bytes = build_zip(session_dir)
            st.download_button(
                label     = f"⬇️  Download #{entry_number} Entry Amazeum LIVE TEST EverGreen",
                data      = zip_bytes,
                file_name = f"{session_dir.name}.zip",
                mime      = "application/zip",
                use_container_width=True,
                key       = "dl_live_session",
            )

    st.divider()
    _, next_col, _ = st.columns([1, 2, 1])
    with next_col:
        if st.button(
            "🔁  Ready for Next Throw →",
            use_container_width=True,
            type="primary",
            key="ai_next_throw",
        ):
            for key in (*_THROW_SESSION_KEYS, f"_verified_{entry_number}"):
                st.session_state.pop(key, None)
            set_state("READY")
            st.rerun()


def screen_show_analysis() -> None:
    st.markdown(
        '<div class="k-eyebrow">STEP 2 OF 3</div>'
        '<div class="k-title">🤖  What the AI sees</div>'
        '<div class="k-sub">Green = detected edges · each frame scored for sharpness as it fell</div>',
        unsafe_allow_html=True,
    )

    annotated = st.session_state.get("annotated_frames", [])
    blurs     = st.session_state.get("blur_scores",      [])
    d_idx     = st.session_state.get("display_indices",  [])

    if not annotated or not d_idx:
        set_state("LABEL"); st.rerun(); return

    if len(blurs) > 2:
        df = pd.DataFrame({"Frame": range(len(blurs)), "Sharpness": blurs})
        st.line_chart(df.set_index("Frame")["Sharpness"], height=110)

    # ── Frame grid — branded, hover-lifts, with sharp/blurry labels ───────
    cells = []
    for idx in d_idx:
        b   = blurs[idx] if idx < len(blurs) else 0.0
        tag = "Sharp ✓" if b > 150 else ("Blurry" if b < 50 else "OK")
        # The image is rendered with st.image below — collect refs, then layout
        cells.append((idx, b, tag))
    n_cols = min(4, len(cells))
    cols   = st.columns(n_cols)
    for pos, (idx, b, tag) in enumerate(cells):
        with cols[pos % n_cols]:
            rgb = cv2.cvtColor(annotated[idx], cv2.COLOR_BGR2RGB)
            st.image(rgb, use_container_width=True)
            st.markdown(
                f'<div class="frame-cap" style="text-align:center;margin-top:4px;">'
                f'Frame <span class="k-mono" style="color:var(--brand);">{idx+1}</span> · '
                f'{tag} · <span class="k-mono">{b:.0f}</span></div>',
                unsafe_allow_html=True,
            )

    st.divider()
    total       = len(blurs)
    sharp_count = sum(1 for b in blurs if b > 150)
    best_score  = max(blurs) if blurs else 0.0
    c1, c2, c3  = st.columns(3)
    c1.metric("Frames captured", total)
    c2.metric("Sharp frames",    f"{sharp_count} / {total}")
    c3.metric("Peak sharpness",  f"{best_score:.0f}")

    entry_number = st.session_state.get("entry_number", "?")
    st.markdown(
        f'<div class="k-caption">'
        f'Session folder: <strong>#{entry_number} Entry Amazeum Training EverGreen</strong></div>',
        unsafe_allow_html=True,
    )

    st.divider()
    _, col, _ = st.columns([1, 2, 1])
    with col:
        if st.button(
            "✏️  LABEL THIS THROW →",
            use_container_width=True,
            type="primary",
            key="goto_label",
        ):
            set_state("LABEL"); st.rerun()


def screen_label() -> None:
    st.markdown(
        '<div class="k-eyebrow">FINAL STEP</div>'
        '<div class="k-title">📝  What did you scan?</div>',
        unsafe_allow_html=True,
    )

    frames          = st.session_state.get("captured_frames", [])
    blurs           = st.session_state.get("blur_scores",     [])
    d_idx           = st.session_state.get("display_indices", [])
    session_dir_str = st.session_state.get("session_dir",     "")
    entry_number    = st.session_state.get("entry_number",    None)
    session_id      = st.session_state.get("session_id",      "")

    # Guard: session state lost (e.g. browser refresh) — restart cleanly
    if not entry_number or not session_dir_str:
        st.warning("Session expired — starting over.")
        time.sleep(1.5)
        set_state("READY"); st.rerun(); return

    session_dir = Path(session_dir_str)

    if frames and d_idx and blurs:
        safe_best = max(
            (i for i in d_idx if i < len(blurs) and i < len(frames)),
            key=lambda i: blurs[i],
            default=None,
        )
        if safe_best is not None:
            _, col, _ = st.columns([1, 2, 1])
            with col:
                rgb = cv2.cvtColor(frames[safe_best], cv2.COLOR_BGR2RGB)
                st.image(
                    rgb,
                    caption=f"Sharpest frame · score {blurs[safe_best]:.0f}",
                    use_container_width=True,
                )

    st.divider()
    st.markdown(
        '<div class="k-section"><span class="dot"></span>Pick the material</div>',
        unsafe_allow_html=True,
    )
    item_type = st.radio(
        "Material", ITEM_TYPES, horizontal=True,
        label_visibility="collapsed", key="sel_type",
    )
    st.markdown(
        '<div class="k-section"><span class="dot"></span>Type the brand</div>',
        unsafe_allow_html=True,
    )
    brand = st.text_input(
        "Brand", key="sel_brand",
        placeholder="e.g.  Coca-Cola  /  Pepsi  /  Sprite…",
        label_visibility="collapsed",
    )
    st.markdown(
        f'<div class="k-caption">Orientation: <strong>{ORIENTATION}</strong> · fixed for this event</div>',
        unsafe_allow_html=True,
    )

    st.divider()
    _, col, _ = st.columns([1, 2, 1])
    with col:
        ready = brand.strip() != ""
        if st.button(
            "✅  ADD TO DATASET",
            use_container_width=True,
            type="primary",
            key="add_to_dataset",
            disabled=not ready,
        ):
            brand_clean = brand.strip()

            if session_dir.exists():
                save_info_json(
                    session_dir  = session_dir,
                    brand        = brand_clean,
                    item_type    = item_type,
                    entry_number = entry_number,
                    blur_scores  = blurs,
                    frame_count  = len(frames),
                    session_id   = session_id,
                )

            save_item(
                entry_number = entry_number,
                session_id   = session_id,
                folder_name  = session_dir.name,
                item_type    = item_type,
                brand        = brand_clean,
                frame_count  = len(frames),
                blur_scores  = blurs,
                best_frames  = d_idx,
            )
            st.session_state.saved_type  = item_type
            st.session_state.saved_brand = brand_clean
            set_state("DASHBOARD")
            st.rerun()

        if not ready:
            st.markdown(
                '<div class="k-caption" style="margin-top:.5rem;">'
                '⬆ Type a brand name above to continue</div>',
                unsafe_allow_html=True,
            )


def screen_dashboard() -> None:
    item_type       = st.session_state.get("saved_type",   "")
    brand           = st.session_state.get("saved_brand",  "")
    entry_number    = st.session_state.get("entry_number", 1)
    session_dir_str = st.session_state.get("session_dir",  "")
    session_dir     = Path(session_dir_str) if session_dir_str else None

    # ── Save confirmation (the quieter peak) ───────────────────────────────
    saved_toast(entry_number, brand, item_type)

    # ── Per-session download ──────────────────────────────────────────────
    if session_dir and session_dir.exists():
        zip_name = f"{session_dir.name}.zip"
        _, dl_col, _ = st.columns([1, 2, 1])
        with dl_col:
            zip_bytes = build_zip(session_dir)
            st.download_button(
                label     = f"⬇️  Download  #{entry_number} Entry Amazeum Training EverGreen",
                data      = zip_bytes,
                file_name = zip_name,
                mime      = "application/zip",
                use_container_width=True,
                key       = "dl_session",
            )
        raw_count  = len(list((session_dir / "raw").glob("*.jpg")))
        edge_count = len(list((session_dir / "edge").glob("*.jpg")))
        st.markdown(
            f'<div class="k-caption">'
            f'Contains: <strong>{raw_count}</strong> raw frames  ·  '
            f'<strong>{edge_count}</strong> edge frames  ·  throw.mp4  ·  '
            f'labels.csv  ·  info.json</div>',
            unsafe_allow_html=True,
        )

    # ── Download ALL sessions ─────────────────────────────────────────────
    if FRAMES_DIR.exists():
        all_session_dirs = [d for d in FRAMES_DIR.iterdir() if d.is_dir()]
        n_sessions = len(all_session_dirs)
        if n_sessions > 1:
            st.divider()
            _, all_col, _ = st.columns([1, 2, 1])
            with all_col:
                # Rebuild only when the session count changes
                cached_n = st.session_state.get("_all_zip_n", -1)
                if cached_n != n_sessions:
                    with st.spinner("Building full dataset zip…"):
                        all_zip_bytes, _ = build_all_zip()
                    st.session_state._all_zip_bytes = all_zip_bytes
                    st.session_state._all_zip_n     = n_sessions
                else:
                    all_zip_bytes = st.session_state._all_zip_bytes

                ts_tag = datetime.now().strftime("%Y%m%d_%H%M")
                st.download_button(
                    label     = f"📦  Download ALL {n_sessions} Sessions"
                                f" — Amazeum EverGreen Dataset",
                    data      = all_zip_bytes,
                    file_name = f"Amazeum_EverGreen_Dataset_{ts_tag}.zip",
                    mime      = "application/zip",
                    use_container_width=True,
                    key       = "dl_all",
                )
            st.markdown(
                f'<div class="k-caption">'
                f'Full dataset: <strong>{n_sessions}</strong> session folders · all raw frames, '
                f'edge frames, videos, labels.csv & info.json</div>',
                unsafe_allow_html=True,
            )

    st.divider()

    # ── Dataset balance — the new branded balance cards ───────────────────
    by_brand, by_type = get_stats()

    section_title("Dataset balance")
    c1, c2 = st.columns(2)
    cards = "".join(
        balance_card(t, by_type.get(t, 0), TARGET_COUNT)
        for t in ITEM_TYPES
    )
    st.markdown(f'<div class="k-balance">{cards}</div>', unsafe_allow_html=True)

    if by_brand:
        st.divider()
        section_title("Brands collected so far")
        df       = pd.DataFrame(by_brand, columns=["Type", "Brand", "Count"])
        df["Label"] = df["Brand"] + " (" + df["Type"].str[:3] + ")"
        st.bar_chart(
            df.set_index("Label")[["Count"]].sort_values("Count", ascending=False),
            height=220,
        )

        st.divider()
        if by_type:
            least_type  = min(ITEM_TYPES, key=lambda t: by_type.get(t, 0))
            most_type   = max(ITEM_TYPES, key=lambda t: by_type.get(t, 0))
            least_count = by_type.get(least_type, 0)
            most_count  = by_type.get(most_type,  0)
            if most_count > 0 and least_count < most_count * 0.85:
                next_up_card(
                    "🥫" if least_type == "Aluminum Can" else "♻️",
                    f"More {least_type}s",
                    f"You have {least_count} vs {most_count} {most_type}s. "
                    f"Balance the types first!",
                )
            elif by_brand:
                rarest = min(by_brand, key=lambda r: r[2])
                next_up_card(
                    "🎯",
                    f"{rarest[1]}",
                    f"({rarest[0]}) — only {rarest[2]} sample(s). Get more of this brand!",
                )
    else:
        st.markdown(
            '<div class="k-caption" style="margin-top:1rem;">'
            'First entry! Keep collecting — the chart appears once you have more data.</div>',
            unsafe_allow_html=True,
        )

    # ── Bottom row ────────────────────────────────────────────────────────
    st.divider()
    _, close_col = st.columns([3, 1])
    with close_col:
        if st.button(
            "Ready to Close  →",
            use_container_width=True,
            key="dashboard_close",
        ):
            for key in [
                "captured_frames", "blur_scores", "edge_frames",
                "annotated_frames", "display_indices", "session_id",
                "session_dir", "entry_number",
                "saved_type", "saved_brand", "sel_type", "sel_brand",
                "_all_zip_bytes", "_all_zip_n",
            ]:
                st.session_state.pop(key, None)
            set_state("READY")
            st.rerun()


# ─── Public / Developer Mode Gate ──────────────────────────────────────────────

DEVELOPER_IDLE_TIMEOUT_SECS = 300  # 5 minutes


@st.fragment(run_every=30)
def _developer_idle_watchdog() -> None:
    """Guards against staff leaving Developer Mode open and walking away — the
    next visitor shouldn't land on the operator console with confidence
    numbers and debug info exposed. Fragment ticks (run_every) rerun only this
    function's own body, never the top-level script, so _last_activity_ts
    only advances on genuine user interaction (main() sets it on every real
    rerun) — never on this watchdog's own 30-second polling tick."""
    last = st.session_state.get("_last_activity_ts", time.time())
    if time.time() - last > DEVELOPER_IDLE_TIMEOUT_SECS:
        st.session_state.app_mode = "public"
        set_state("READY")
        st.rerun()


def screen_mode_gate() -> None:
    """The very first thing shown when app_mode is unset. Public is the big,
    obvious default action for a kiosk sitting in a museum; Developer Mode
    requires a second, deliberate confirm tap so a single accidental touch
    from a visitor can't land on the operator console."""
    hero_title(eyebrow="AMAZEUM × EVERGREEN")
    st.markdown(
        '<div class="k-sub">Recycling, identified by AI — every scan helps us learn</div>',
        unsafe_allow_html=True,
    )
    st.divider()

    # ── Two-card mode selector — kid-friendly tap target ───────────────────
    _, col, _ = st.columns([1, 4, 1])
    with col:
        if st.button(
            "▶  START — SCAN MY ITEM",
            use_container_width=True,
            type="primary",
            key="mode_public",
        ):
            st.session_state.app_mode = "public"
            set_state("READY")
            st.rerun()
        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
        if not st.session_state.get("_show_staff_confirm"):
            if st.button(
                "⚙  Staff Access",
                use_container_width=False,
                key="mode_staff_initial",
            ):
                st.session_state._show_staff_confirm = True
                st.rerun()
        else:
            st.markdown(
                '<div class="k-caption"><strong>Staff only — confirm to enter the operator console</strong></div>',
                unsafe_allow_html=True,
            )
            cs1, cs2 = st.columns(2)
            with cs1:
                if st.button(
                    "Enter Developer Mode",
                    use_container_width=True,
                    type="primary",
                    key="mode_staff_confirm",
                ):
                    st.session_state.app_mode = "developer"
                    st.session_state.pop("_show_staff_confirm", None)
                    set_state("READY")
                    st.rerun()
            with cs2:
                if st.button("Cancel", use_container_width=True, key="mode_staff_cancel"):
                    st.session_state.pop("_show_staff_confirm", None)
                    st.rerun()


# ─── Public Mode screens ────────────────────────────────────────────────────────

FACTS = [
    "Aluminum cans can be recycled and back on shelves in as little as 60 days.",
    "Recycling aluminum uses about 95% less energy than making new aluminum from raw ore.",
    "A plastic (PET) bottle can take hundreds of years to break down in a landfill.",
    "Aluminum can be recycled again and again without ever losing quality.",
    "Recycling one aluminum can saves enough energy to run a TV for about three hours.",
]


def screen_public_ready() -> None:
    hero_title(eyebrow="AMAZEUM × EVERGREEN")
    st.markdown(
        '<div class="k-sub">Drop something in the bin — then press <strong style="color:var(--brand);">SCAN</strong></div>',
        unsafe_allow_html=True,
    )

    settings = load_public_settings()

    if "cameras" not in st.session_state:
        st.session_state.cameras = discover_cameras()
    if "selected_camera" not in st.session_state:
        saved = load_camera_selection_from_disk()
        if saved:
            st.session_state.selected_camera = saved

    active_cam      = resolve_selected_camera(st.session_state.cameras)
    missing_models  = live_test_models_available()
    request_camera_access()
    cam_blocked     = camera_authorization_status() in ("denied", "undetermined")

    if active_cam is None or missing_models or cam_blocked:
        st.divider()
        _, col, _ = st.columns([1, 2, 1])
        with col:
            st.info("🛠  This kiosk is taking a short break — please find a staff member.")
            if cam_blocked and st.button("🔄  Check camera again", use_container_width=True, key="public_cam_retry"):
                st.rerun()
        return

    # ── Live camera preview (the "we're alive and ready" anchor) ──────────
    if settings["camera_feed"]:
        _, prev_col, _ = st.columns([1, 2, 1])
        with prev_col:
            _camera_preview(active_cam, detect=True)

    # ── Impact counter + recycling fact — social proof + education ─────────
    st.divider()
    if settings["impact_counter"] or settings["facts"]:
        all_time, today = get_public_impact_stats()
        if settings["impact_counter"]:
            stat_row(all_time=f"{all_time} items identified here", today=f"{today} today")
        if settings["facts"]:
            fact = st.session_state.setdefault("_public_fact", random.choice(FACTS))
            st.markdown(
                f'<div class="k-caption" style="margin-top:.5rem;font-size:1rem;">'
                f'💡 <span style="color:var(--ink-2);">{fact}</span></div>',
                unsafe_allow_html=True,
            )

    # ── Primary action: the giant scan button ──────────────────────────────
    st.divider()
    _, col, _ = st.columns([1, 2, 1])
    with col:
        if st.button(
            "📷  SCAN MY ITEM",
            use_container_width=True,
            type="primary",
            key="public_scan",
        ):
            release_preview_capture()
            st.session_state.pop("_public_fact", None)  # fresh fact for next time
            entry_num = get_next_live_entry_number()
            st.session_state.entry_number    = entry_num
            st.session_state.session_id      = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            st.session_state.captured_frames = []
            st.session_state.blur_scores     = []
            st.session_state.edge_frames     = []
            st.session_state.display_indices = []
            st.session_state.session_dir     = ""
            set_state("RECORDING")
            st.rerun()


def screen_public_result() -> None:
    """Public Mode only — runs the exact same detector inference as
    Developer's Live AI Test Mode, but shows nothing except a friendly
    result. Confidence numbers, per-frame detail, and needs_review are never
    surfaced to a visitor; the flag is fully silent (async human-in-the-loop
    review happens later, in Developer Mode's Review Queue)."""
    frames          = st.session_state.get("captured_frames", [])
    d_idx           = st.session_state.get("display_indices", [])
    session_dir_str = st.session_state.get("session_dir",     "")
    entry_number    = st.session_state.get("entry_number",    None)
    session_id      = st.session_state.get("session_id",      "")

    if not entry_number or not session_dir_str or not frames or not d_idx:
        st.warning("Let's try that again…")
        time.sleep(1.5)
        set_state("READY"); st.rerun(); return

    session_dir = Path(session_dir_str)

    # Run inference once per scan — same run-once guard as Developer's
    # screen_ai_analysis(); without it, any rerun (button click) would
    # re-run the model and re-fire the DB upsert.
    if st.session_state.get("_ai_results_entry") != entry_number:
        per_frame_results, summary = analyse_scan(
            frames, d_idx, entry_number, session_dir, session_id, source="public",
        )
        st.session_state._ai_results_entry = entry_number
        st.session_state._ai_summary       = summary
        st.session_state._ai_winner        = can_label(summary)
        best = max(per_frame_results, key=lambda r: len(r["detections"]))
        st.session_state._ai_per_frame     = [best]

    winner  = st.session_state._ai_winner
    summary = st.session_state._ai_summary

    # ── The verdict — emotional peak. Big emoji, display title, friendly copy,
    # optional confetti burst. Phase 6 from the ui-ux-pro-max playbook. ─────
    if winner is None:
        verdict_card(
            emoji="🫙",
            title_html="The bin looks <span class='accent'>empty!</span>",
            sub="Drop something in and scan again — every scan helps us learn.",
            meta="Nothing spotted yet",
            compact=False,
            confetti=False,
        )
    else:
        present = [k for k in TRASH_KINDS if summary[k]["present"]]
        names = {"PET Plastic": "PET Plastic", "Aluminum": "Aluminum", "Other": "Other stuff"}
        found = " &amp; ".join(f"{_KIND_EMOJI[k]} {names[k]}" for k in present)
        tips = []
        if "PET Plastic" in present:
            tips.append("plastic bottles can be recycled — caps off")
        if "Aluminum" in present:
            tips.append("aluminum cans recycle again and again")
        if "Other" in present:
            tips.append("the other items may belong in the trash")
        verdict_card(
            emoji="🔎",
            title_html=f"We spotted <span class='accent'>{found}</span>",
            sub=f"In the bin right now: {_kinds_sentence(summary)}.",
            meta=("Did you know: " + "; ".join(tips)) if tips else None,
        )
        _, img_col, _ = st.columns([1, 2, 1])
        with img_col:
            st.markdown(
                f'<div class="ai-card"><img src="data:image/jpeg;base64,'
                f'{_b64_jpeg(st.session_state._ai_per_frame[0]["annot"])}"/></div>',
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)
    _, col, _ = st.columns([1, 2, 1])
    with col:
        if st.button(
            "🔁  Scan Another Item",
            use_container_width=True,
            type="primary",
            key="public_scan_again",
        ):
            for key in _THROW_SESSION_KEYS:
                st.session_state.pop(key, None)
            set_state("READY")
            st.rerun()


# ─── Developer-only: Public Mode Settings + Review Queue ───────────────────────

def _camera_angle_settings() -> None:
    """Staff tool: mark the four corners of the bin floor so a tilted, off-centre
    camera picture is straightened before the AI models look at it."""
    view = load_view(CAMERA_VIEW_FILE)
    _, col, _ = st.columns([1, 2, 1])
    with col:
        st.markdown("#### 📐  Camera angle correction")
        st.caption(
            "Use this when the camera is mounted off to one side and tilted instead of "
            "looking straight down. Take a picture, move the four numbered corners onto "
            "the corners of the bin floor, and the kiosk will straighten every frame."
        )
        enabled = st.toggle("Straighten the camera picture", value=view["enabled"], key="view_enabled")

        if st.button("📸  Take a picture from the camera", use_container_width=True, key="view_snap"):
            cam = resolve_selected_camera(discover_cameras())
            shot = None
            if cam is not None:
                release_preview_capture()
                try:
                    cap = cv2.VideoCapture(cam["index"], _CV2_BACKEND)
                    ok = False
                    for _ in range(8):   # let exposure settle
                        ok, shot = cap.read()
                    cap.release()
                    shot = shot if ok else None
                except Exception:
                    shot = None
            if shot is None:
                st.error("Could not get a picture from the camera.")
            else:
                st.session_state["_view_snapshot"] = shot

        names = ("1 · far left", "2 · far right", "3 · near right", "4 · near left")
        corners = []
        for i, (name, (x, y)) in enumerate(zip(names, view["corners"])):
            cx, cy = st.columns(2)
            nx = cx.slider(f"Corner {name} — across", 0, 100, int(round(x * 100)), key=f"view_x{i}")
            ny = cy.slider(f"Corner {name} — down", 0, 100, int(round(y * 100)), key=f"view_y{i}")
            corners.append([nx / 100, ny / 100])

        ok_shape = valid_corners(corners)
        if not ok_shape:
            st.warning("Those four corners cross over each other — keep them in order 1 → 2 → 3 → 4 around the floor.")
        new_view = {"enabled": enabled and ok_shape, "corners": corners if ok_shape else view["corners"]}
        if new_view != view:
            save_view(CAMERA_VIEW_FILE, new_view)

        shot = st.session_state.get("_view_snapshot")
        if shot is not None:
            a, b = st.columns(2)
            a.image(cv2.cvtColor(draw_corners(shot, corners), cv2.COLOR_BGR2RGB),
                    caption="Camera picture with the marked floor", use_container_width=True)
            if ok_shape:
                fixed = correct_view(shot, {"enabled": True, "corners": corners})
                b.image(cv2.cvtColor(fixed, cv2.COLOR_BGR2RGB),
                        caption="Straightened (what the AI will see)", use_container_width=True)


def screen_public_settings() -> None:
    st.markdown(
        '<div class="k-eyebrow">STAFF ONLY</div>'
        '<div class="k-title">⚙️  Public mode settings</div>'
        '<div class="k-sub">Controls what visitors see on the kiosk</div>',
        unsafe_allow_html=True,
    )
    st.divider()

    settings = load_public_settings()

    _, col, _ = st.columns([1, 2, 1])
    with col:
        camera_feed    = st.toggle("📷  Show live camera feed", value=settings["camera_feed"])
        impact_counter = st.toggle("🌍  Show impact counter",   value=settings["impact_counter"])
        facts          = st.toggle("💡  Show recycling facts",  value=settings["facts"])

        new_settings = {
            "camera_feed": camera_feed,
            "impact_counter": impact_counter,
            "facts": facts,
        }
        if new_settings != settings:
            save_public_settings(new_settings)
            st.rerun()

    st.divider()
    _camera_angle_settings()

    st.divider()
    _, col, _ = st.columns([1, 2, 1])
    with col:
        if st.button("← Back", use_container_width=True, key="settings_back"):
            set_state("READY")
            st.rerun()


def screen_review_queue() -> None:
    """Human-in-the-loop review, kept deliberately minimal: an operator picks
    the correct material and that correction is durably stored as ground
    truth on the row. No retraining pipeline, no auto-export — a follow-up."""
    st.markdown(
        '<div class="k-eyebrow">HUMAN-IN-THE-LOOP</div>'
        '<div class="k-title">🔍  Review queue</div>',
        unsafe_allow_html=True,
    )

    queue = get_review_queue()

    if not queue:
        st.markdown(
            '<div class="k-sub">Nothing to review — every recent throw was '
            'confident enough to auto-accept. 🎉</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="k-sub">'
            f'<span class="pill pill--review">{len(queue)} pending</span>'
            f' &nbsp;throw(s) need a human look</div>',
            unsafe_allow_html=True,
        )

    st.divider()

    reason_labels = {
        "low_confidence":                   "Low confidence",
        "low_detection_rate":                "Low detection rate",
        "low_confidence+low_detection_rate": "Low confidence + low detection rate",
    }

    for row in queue:
        entry_number = row["entry_number"]
        session_dir  = LIVE_FRAMES_DIR / row["session_folder"]
        raw_dir      = session_dir / "raw"
        thumb_files  = sorted(raw_dir.glob("*.jpg")) if raw_dir.exists() else []

        c1, c2 = st.columns([1, 2])
        with c1:
            if thumb_files:
                st.image(str(thumb_files[0]), use_container_width=True)
            else:
                st.markdown(
                    '<div class="k-caption">(no image available)</div>',
                    unsafe_allow_html=True,
                )
        with c2:
            st.markdown(
                f'<div class="k-section" style="font-size:1.15rem;margin-top:0;">'
                f'<span class="dot"></span>Entry #{entry_number}'
                f'<span class="pill" style="margin-left:8px;background:rgba(107,128,119,.15);'
                f'color:var(--ink-2);border:1px solid var(--line);">'
                f'{row["source"]}</span></div>',
                unsafe_allow_html=True,
            )
            ai_guess = row['ensemble_class'] or 'nothing'
            st.markdown(
                f'<div style="margin:.4rem 0;">'
                f'AI guessed: <strong style="color:var(--brand);">{ai_guess}</strong></div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div class="k-caption" style="text-align:left;">'
                f'Confidence: <strong>{(row["hitl_confidence"] or 0) * 100:.0f}%</strong> · '
                f'Detection rate: <strong>{(row["detection_rate"] or 0) * 100:.0f}%</strong><br>'
                f'Reason: {reason_labels.get(row["review_reason"], row["review_reason"])}'
                f'</div>',
                unsafe_allow_html=True,
            )

        b1, b2, b3 = st.columns(3)
        with b1:
            if st.button("🥫 Aluminum", key=f"rev_al_{entry_number}", use_container_width=True):
                resolve_review_item(entry_number, "Aluminum")
                st.rerun()
        with b2:
            if st.button("♻️ PET Bottle", key=f"rev_pet_{entry_number}", use_container_width=True):
                resolve_review_item(entry_number, "PET Plastic")
                st.rerun()
        with b3:
            if st.button("🗑️ Other", key=f"rev_con_{entry_number}", use_container_width=True):
                resolve_review_item(entry_number, "Other")
                st.rerun()

        st.divider()

    _, col, _ = st.columns([1, 2, 1])
    with col:
        if st.button("← Back", use_container_width=True, key="review_back"):
            set_state("READY")
            st.rerun()


# ─── Entry Point ──────────────────────────────────────────────────────────────
def main() -> None:
    st.set_page_config(
        page_title            = "Evergreen Kiosk",
        page_icon             = "♻️",
        layout                = "wide",
        initial_sidebar_state = "collapsed",
    )
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    init_db()
    inject_css()

    # Any real (non-fragment) rerun = genuine user interaction. Fragment ticks
    # (run_every=...) never reach this line, so this only advances on actual
    # activity — see _developer_idle_watchdog()'s docstring for why that matters.
    st.session_state["_last_activity_ts"] = time.time()

    if st.session_state.get("app_mode") is None:
        screen_mode_gate()
        return

    app_mode = st.session_state.app_mode
    if app_mode == "developer":
        _developer_idle_watchdog()

    state = get_state()
    if state == "READY":
        # NOT a ternary expression statement: Streamlit's magic-command auto
        # display wraps bare ternaries (their AST node is an IfExp, which
        # magic doesn't recognize as an exempt st.* call) in st.write(...),
        # rendering a stray "None" — proper if/else avoids that entirely.
        if app_mode == "public":
            screen_public_ready()
        else:
            screen_ready()
    elif state == "RECORDING":     screen_recording()
    elif state == "PROCESSING":    screen_processing()
    elif state == "SHOW_ANALYSIS": screen_show_analysis()
    elif state == "LABEL":         screen_label()
    elif state == "DASHBOARD":     screen_dashboard()
    elif state == "AI_ANALYSIS":
        if app_mode == "public":
            screen_public_result()
        else:
            screen_ai_analysis()
    elif state == "PUBLIC_SETTINGS": screen_public_settings()
    elif state == "REVIEW_QUEUE":    screen_review_queue()
    else:
        set_state("READY"); st.rerun()


if __name__ == "__main__":
    # Assignment (not a bare expression) so Streamlit's magic-command auto
    # display doesn't render main()'s None return value at the page bottom.
    _ = main()
