from __future__ import annotations
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Iterable

from .constants import DB_PATH, ensure_dirs


def now() -> str:
    return datetime.utcnow().isoformat(timespec="seconds")


@contextmanager
def connect():
    ensure_dirs()
    con = sqlite3.connect(str(DB_PATH))
    con.row_factory = sqlite3.Row
    try:
        yield con
        con.commit()
    finally:
        con.close()


def _rows(cur) -> list[dict]:
    return [dict(r) for r in cur.fetchall()]


def init_db() -> None:
    with connect() as con:
        con.executescript('''
        PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS samples (
            sample_id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            status TEXT NOT NULL,
            video_path TEXT,
            sample_name TEXT NOT NULL DEFAULT '',
            frame_count INTEGER DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS kid_answers (
            sample_id TEXT PRIMARY KEY,
            material TEXT,
            liquid_level TEXT,
            brand TEXT,
            material_class_guess TEXT,
            saved_at TEXT,
            FOREIGN KEY(sample_id) REFERENCES samples(sample_id)
        );
        CREATE TABLE IF NOT EXISTS frames (
            frame_id TEXT PRIMARY KEY,
            sample_id TEXT NOT NULL,
            frame_number INTEGER,
            time_sec REAL,
            category TEXT,
            file_path TEXT,
            bucket_path TEXT,
            blur_score REAL DEFAULT 0,
            motion_score REAL DEFAULT 0,
            is_selected INTEGER DEFAULT 0,
            is_rejected INTEGER DEFAULT 0,
            is_blurry_keep INTEGER DEFAULT 0,
            is_side_facing INTEGER DEFAULT 1,
            updated_at TEXT,
            FOREIGN KEY(sample_id) REFERENCES samples(sample_id)
        );
        CREATE TABLE IF NOT EXISTS admin_reviews (
            sample_id TEXT PRIMARY KEY,
            approved INTEGER DEFAULT 0,
            corrected_class TEXT,
            is_side_facing INTEGER DEFAULT 0,
            notes TEXT,
            saved_at TEXT,
            FOREIGN KEY(sample_id) REFERENCES samples(sample_id)
        );
        CREATE TABLE IF NOT EXISTS annotations (
            annotation_id TEXT PRIMARY KEY,
            sample_id TEXT NOT NULL,
            frame_id TEXT NOT NULL UNIQUE,
            class_label TEXT NOT NULL,
            bbox_cx REAL NOT NULL,
            bbox_cy REAL NOT NULL,
            bbox_w REAL NOT NULL,
            bbox_h REAL NOT NULL,
            is_selected INTEGER DEFAULT 1,
            is_side_facing INTEGER DEFAULT 1,
            admin_notes TEXT,
            frame_path TEXT,
            category TEXT,
            saved_at TEXT,
            FOREIGN KEY(sample_id) REFERENCES samples(sample_id),
            FOREIGN KEY(frame_id) REFERENCES frames(frame_id)
        );
        CREATE TABLE IF NOT EXISTS keypoints (
            annotation_id TEXT NOT NULL,
            kp_index INTEGER NOT NULL,
            name TEXT,
            x_norm REAL DEFAULT 0,
            y_norm REAL DEFAULT 0,
            visibility INTEGER DEFAULT 0,
            PRIMARY KEY(annotation_id, kp_index),
            FOREIGN KEY(annotation_id) REFERENCES annotations(annotation_id)
        );
        CREATE TABLE IF NOT EXISTS dataset_splits (
            version TEXT NOT NULL,
            sample_id TEXT NOT NULL,
            split TEXT NOT NULL,
            created_at TEXT,
            PRIMARY KEY(version, sample_id)
        );
        CREATE TABLE IF NOT EXISTS training_runs (
            run_id TEXT PRIMARY KEY,
            run_type TEXT,
            dataset_version TEXT,
            command TEXT,
            status TEXT,
            started_at TEXT,
            ended_at TEXT,
            best_pt_path TEXT,
            last_pt_path TEXT,
            metrics_path TEXT,
            notes TEXT
        );
        ''')
        columns = {row[1] for row in con.execute("PRAGMA table_info(samples)")}
        if "sample_name" not in columns:
            con.execute("ALTER TABLE samples ADD COLUMN sample_name TEXT NOT NULL DEFAULT ''")


def update_sample_name(sample_id: str, sample_name: str) -> None:
    with connect() as con:
        con.execute("UPDATE samples SET sample_name=?, updated_at=? WHERE sample_id=?", (sample_name.strip(), now(), sample_id))


def create_sample(sample_id: str, video_path: str = "", status: str = "created") -> None:
    with connect() as con:
        con.execute('''INSERT OR IGNORE INTO samples(sample_id, created_at, updated_at, status, video_path)
                       VALUES(?,?,?,?,?)''', (sample_id, now(), now(), status, video_path))


def update_sample_status(sample_id: str, status: str, video_path: str | None = None, frame_count: int | None = None) -> None:
    create_sample(sample_id)
    fields = ["status=?", "updated_at=?"]
    vals: list = [status, now()]
    if video_path is not None:
        fields.append("video_path=?"); vals.append(video_path)
    if frame_count is not None:
        fields.append("frame_count=?"); vals.append(int(frame_count))
    vals.append(sample_id)
    with connect() as con:
        con.execute(f"UPDATE samples SET {', '.join(fields)} WHERE sample_id=?", vals)


def list_samples() -> list[dict]:
    with connect() as con:
        return _rows(con.execute("SELECT * FROM samples ORDER BY created_at DESC"))


def get_sample(sample_id: str) -> dict | None:
    with connect() as con:
        row = con.execute("SELECT * FROM samples WHERE sample_id=?", (sample_id,)).fetchone()
        return dict(row) if row else None


def save_kid_answer(sample_id: str, material: str, liquid_level: str, brand: str, material_class_guess: str) -> None:
    create_sample(sample_id)
    with connect() as con:
        con.execute('''INSERT OR REPLACE INTO kid_answers(sample_id, material, liquid_level, brand, material_class_guess, saved_at)
                       VALUES(?,?,?,?,?,?)''', (sample_id, material, liquid_level, brand, material_class_guess, now()))


def get_kid_answer(sample_id: str) -> dict | None:
    with connect() as con:
        row = con.execute("SELECT * FROM kid_answers WHERE sample_id=?", (sample_id,)).fetchone()
        return dict(row) if row else None


def save_frame(frame: dict) -> None:
    with connect() as con:
        con.execute('''INSERT OR REPLACE INTO frames(
            frame_id, sample_id, frame_number, time_sec, category, file_path, bucket_path,
            blur_score, motion_score, is_selected, is_rejected, is_blurry_keep, is_side_facing, updated_at)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)''', (
            frame["frame_id"], frame["sample_id"], frame.get("frame_number"), frame.get("time_sec"),
            frame.get("category"), frame.get("file_path"), frame.get("bucket_path"), frame.get("blur_score", 0),
            frame.get("motion_score", 0), int(frame.get("is_selected", 0)), int(frame.get("is_rejected", 0)),
            int(frame.get("is_blurry_keep", 0)), int(frame.get("is_side_facing", 1)), now()))


def save_frames(frames: Iterable[dict]) -> None:
    for f in frames:
        save_frame(f)


def get_frames(sample_id: str) -> list[dict]:
    with connect() as con:
        return _rows(con.execute("SELECT * FROM frames WHERE sample_id=? ORDER BY frame_number", (sample_id,)))


def get_frame(frame_id: str) -> dict | None:
    with connect() as con:
        row = con.execute("SELECT * FROM frames WHERE frame_id=?", (frame_id,)).fetchone()
        return dict(row) if row else None


def update_frame(frame_id: str, **kwargs) -> None:
    if not kwargs:
        return
    kwargs["updated_at"] = now()
    fields = ", ".join([f"{k}=?" for k in kwargs])
    vals = [int(v) if isinstance(v, bool) else v for v in kwargs.values()] + [frame_id]
    with connect() as con:
        con.execute(f"UPDATE frames SET {fields} WHERE frame_id=?", vals)


def get_selected_frames(sample_id: str | None = None) -> list[dict]:
    sql = "SELECT * FROM frames WHERE is_selected=1 AND is_rejected=0"
    vals = []
    if sample_id:
        sql += " AND sample_id=?"; vals.append(sample_id)
    sql += " ORDER BY sample_id, frame_number"
    with connect() as con:
        return _rows(con.execute(sql, vals))


def save_admin_review(sample_id: str, approved: bool, corrected_class: str, is_side_facing: bool, notes: str) -> None:
    create_sample(sample_id)
    with connect() as con:
        con.execute('''INSERT OR REPLACE INTO admin_reviews(sample_id, approved, corrected_class, is_side_facing, notes, saved_at)
                       VALUES(?,?,?,?,?,?)''', (sample_id, int(approved), corrected_class, int(is_side_facing), notes, now()))


def get_admin_review(sample_id: str) -> dict | None:
    with connect() as con:
        row = con.execute("SELECT * FROM admin_reviews WHERE sample_id=?", (sample_id,)).fetchone()
        return dict(row) if row else None


def save_annotation_record(annotation: dict, keypoints: list[dict]) -> str:
    ann_id = annotation["annotation_id"]
    with connect() as con:
        con.execute('''INSERT OR REPLACE INTO annotations(
            annotation_id, sample_id, frame_id, class_label, bbox_cx, bbox_cy, bbox_w, bbox_h,
            is_selected, is_side_facing, admin_notes, frame_path, category, saved_at)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)''', (
            ann_id, annotation["sample_id"], annotation["frame_id"], annotation["class_label"],
            float(annotation["bbox_cx"]), float(annotation["bbox_cy"]), float(annotation["bbox_w"]), float(annotation["bbox_h"]),
            int(annotation.get("is_selected", 1)), int(annotation.get("is_side_facing", 1)), annotation.get("admin_notes", ""),
            annotation.get("frame_path", ""), annotation.get("category", ""), now()))
        con.execute("DELETE FROM keypoints WHERE annotation_id=?", (ann_id,))
        for kp in keypoints:
            con.execute('''INSERT OR REPLACE INTO keypoints(annotation_id, kp_index, name, x_norm, y_norm, visibility)
                           VALUES(?,?,?,?,?,?)''', (ann_id, int(kp["index"]), kp.get("name", ""),
                                                    float(kp.get("x", kp.get("x_norm", 0))),
                                                    float(kp.get("y", kp.get("y_norm", 0))),
                                                    int(kp.get("visibility", 0))))
    return ann_id


def get_annotation(frame_id: str) -> dict | None:
    with connect() as con:
        row = con.execute("SELECT * FROM annotations WHERE frame_id=?", (frame_id,)).fetchone()
        if not row:
            return None
        ann = dict(row)
        ann["keypoints"] = _rows(con.execute("SELECT kp_index as 'index', name, x_norm as x, y_norm as y, visibility FROM keypoints WHERE annotation_id=? ORDER BY kp_index", (ann["annotation_id"],)))
        return ann


def list_annotations(sample_id: str | None = None) -> list[dict]:
    sql = "SELECT * FROM annotations"
    vals = []
    if sample_id:
        sql += " WHERE sample_id=?"; vals.append(sample_id)
    sql += " ORDER BY sample_id, frame_id"
    with connect() as con:
        anns = _rows(con.execute(sql, vals))
        for ann in anns:
            ann["keypoints"] = _rows(con.execute("SELECT kp_index as 'index', name, x_norm as x, y_norm as y, visibility FROM keypoints WHERE annotation_id=? ORDER BY kp_index", (ann["annotation_id"],)))
        return anns


def save_dataset_split(version: str, split_map: dict[str, str]) -> None:
    with connect() as con:
        for sid, split in split_map.items():
            con.execute('''INSERT OR REPLACE INTO dataset_splits(version, sample_id, split, created_at) VALUES(?,?,?,?)''', (version, sid, split, now()))


def get_dataset_splits(version: str | None = None) -> list[dict]:
    sql = "SELECT * FROM dataset_splits"
    vals = []
    if version:
        sql += " WHERE version=?"; vals.append(version)
    sql += " ORDER BY version, split, sample_id"
    with connect() as con:
        return _rows(con.execute(sql, vals))


def create_training_run(run_id: str, run_type: str, dataset_version: str, command: str) -> None:
    with connect() as con:
        con.execute('''INSERT OR REPLACE INTO training_runs(run_id, run_type, dataset_version, command, status, started_at)
                       VALUES(?,?,?,?,?,?)''', (run_id, run_type, dataset_version, command, "running", now()))


def finish_training_run(run_id: str, status: str, best_pt_path: str = "", last_pt_path: str = "", metrics_path: str = "", notes: str = "") -> None:
    with connect() as con:
        con.execute('''UPDATE training_runs SET status=?, ended_at=?, best_pt_path=?, last_pt_path=?, metrics_path=?, notes=? WHERE run_id=?''',
                    (status, now(), best_pt_path, last_pt_path, metrics_path, notes, run_id))


def list_training_runs() -> list[dict]:
    with connect() as con:
        return _rows(con.execute("SELECT * FROM training_runs ORDER BY started_at DESC"))
