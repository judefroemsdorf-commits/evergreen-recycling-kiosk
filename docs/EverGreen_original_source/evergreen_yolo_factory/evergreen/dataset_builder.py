from __future__ import annotations
from pathlib import Path
import json
import random
import shutil
from datetime import datetime
import yaml

from .constants import CLASSES, KPT_SHAPE, FLIP_IDX, YOLO_VERSIONS_DIR, ensure_dirs, PROJECT_DIR, atomic_write_json
from .database import list_annotations, save_dataset_split, update_sample_status
from .annotation_utils import export_yolo_detection_label, export_yolo_pose_label


def _next_version() -> str:
    YOLO_VERSIONS_DIR.mkdir(parents=True, exist_ok=True)
    nums = []
    for p in YOLO_VERSIONS_DIR.glob("dataset_v*"):
        try:
            nums.append(int(p.name.replace("dataset_v", "")))
        except ValueError:
            pass
    return f"dataset_v{(max(nums) + 1 if nums else 1):03d}"


def _split_sample_ids(sample_ids: list[str], ratios=(0.70, 0.15, 0.15), seed=42) -> dict[str, str]:
    ids = sorted(set(sample_ids))
    rnd = random.Random(seed)
    rnd.shuffle(ids)
    n = len(ids)
    if n == 1:
        return {ids[0]: "train"}
    if n == 2:
        return {ids[0]: "train", ids[1]: "test"}
    n_train = max(1, int(round(n * ratios[0])))
    n_val = max(1, int(round(n * ratios[1])))
    if n_train + n_val >= n:
        n_train = max(1, n - 2)
        n_val = 1
    split = {}
    for i, sid in enumerate(ids):
        split[sid] = "train" if i < n_train else "val" if i < n_train + n_val else "test"
    return split


def _write_yaml(base: Path, task: str) -> None:
    data = {
        "path": str(base.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {i: name for i, name in enumerate(CLASSES)},
    }
    if task == "pose":
        data["kpt_shape"] = KPT_SHAPE
        data["flip_idx"] = FLIP_IDX
    (base / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def build_yolo_datasets(split_ratios=(0.70, 0.15, 0.15), seed=42, force_new_version=True) -> dict:
    ensure_dirs()
    anns = [a for a in list_annotations() if int(a.get("is_selected", 1)) == 1]
    if not anns:
        return {"error": "No selected annotations found. Annotate and select frames first."}
    sample_ids = sorted({a["sample_id"] for a in anns})
    split_map = _split_sample_ids(sample_ids, split_ratios, seed)
    version = _next_version() if force_new_version else "dataset_v001"
    root = YOLO_VERSIONS_DIR / version
    if root.exists() and force_new_version:
        raise RuntimeError(f"Dataset version already exists unexpectedly: {root}")
    for task in ("detection", "pose"):
        for split in ("train", "val", "test"):
            (root / task / "images" / split).mkdir(parents=True, exist_ok=True)
            (root / task / "labels" / split).mkdir(parents=True, exist_ok=True)
        _write_yaml(root / task, "pose" if task == "pose" else "detection")

    stats = {"detection": {"train": 0, "val": 0, "test": 0}, "pose": {"train": 0, "val": 0, "test": 0}}
    for ann in anns:
        split = split_map[ann["sample_id"]]
        src = Path(ann.get("frame_path") or "")
        if not src.exists():
            continue
        img_name = f"{ann['frame_id']}{src.suffix.lower() or '.jpg'}"
        for task in ("detection", "pose"):
            img_dst = root / task / "images" / split / img_name
            shutil.copy2(src, img_dst)
            lbl_dst = root / task / "labels" / split / f"{ann['frame_id']}.txt"
            if task == "detection":
                export_yolo_detection_label(ann, lbl_dst)
            else:
                export_yolo_pose_label(ann, lbl_dst)
            stats[task][split] += 1
    save_dataset_split(version, split_map)
    for sid in sample_ids:
        update_sample_status(sid, "dataset_built")
    meta = {
        "version": version,
        "built_at": datetime.utcnow().isoformat(timespec="seconds"),
        "split_rule": "sample_id/video-level; frames from same video never cross train/val/test",
        "train_sample_ids": [sid for sid, sp in split_map.items() if sp == "train"],
        "val_sample_ids": [sid for sid, sp in split_map.items() if sp == "val"],
        "test_sample_ids": [sid for sid, sp in split_map.items() if sp == "test"],
        "detection_stats": stats["detection"],
        "pose_stats": stats["pose"],
        "classes": CLASSES,
        "kpt_shape": KPT_SHAPE,
    }
    atomic_write_json(root / "build_meta.json", meta)
    (root / "README.md").write_text("This dataset was built with video-level sample_id splits. Do not mix frames across splits.\n", encoding="utf-8")
    return {
        "version": version, "root": str(root), "detection_path": str(root / "detection"), "pose_path": str(root / "pose"),
        "train_ids": meta["train_sample_ids"], "val_ids": meta["val_sample_ids"], "test_ids": meta["test_sample_ids"],
        "detection_stats": stats["detection"], "pose_stats": stats["pose"],
    }
