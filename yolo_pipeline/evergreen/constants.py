from __future__ import annotations
from pathlib import Path
from datetime import datetime
import json
import os
import tempfile
import uuid

PIPELINE_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = Path(os.environ.get("EVERGREEN_PROJECT_DIR", str(PIPELINE_DIR / "projects/evergreen_v1"))).expanduser().resolve()
RAW_VIDEOS_DIR = PROJECT_DIR / "raw_videos"
FRAMES_DIR = PROJECT_DIR / "frames"
EARLY_FRAMES_DIR = PROJECT_DIR / "early_frames"
MIDDLE_FRAMES_DIR = PROJECT_DIR / "middle_frames"
LATE_FRAMES_DIR = PROJECT_DIR / "late_frames"
SELECTED_FRAMES_DIR = PROJECT_DIR / "selected_training_frames"
MOTION_BLUR_FRAMES_DIR = PROJECT_DIR / "motion_blur_frames"
REJECTED_FRAMES_DIR = PROJECT_DIR / "rejected_frames"
ANNOTATIONS_DIR = PROJECT_DIR / "annotations"
EDGE_FEATURES_DIR = PROJECT_DIR / "edge_features"
YOLO_VERSIONS_DIR = PROJECT_DIR / "yolo_dataset_versions"
TRAINING_RUNS_DIR = PROJECT_DIR / "training_runs"
EXPORTS_DIR = PROJECT_DIR / "exports"
WRONG_PREDICTIONS_DIR = PROJECT_DIR / "wrong_predictions"
ZIP_PACKAGES_DIR = PROJECT_DIR / "zip_packages"
LOGS_DIR = PROJECT_DIR / "logs"
DB_PATH = PROJECT_DIR / "evergreen.db"

ALL_DIRS = [
    RAW_VIDEOS_DIR, FRAMES_DIR, EARLY_FRAMES_DIR, MIDDLE_FRAMES_DIR, LATE_FRAMES_DIR,
    SELECTED_FRAMES_DIR, MOTION_BLUR_FRAMES_DIR, REJECTED_FRAMES_DIR, ANNOTATIONS_DIR,
    EDGE_FEATURES_DIR, YOLO_VERSIONS_DIR, TRAINING_RUNS_DIR, EXPORTS_DIR,
    WRONG_PREDICTIONS_DIR, ZIP_PACKAGES_DIR, LOGS_DIR,
]

CLASSES = ["PET_bottle", "aluminum_can", "trash_unknown"]
CLASS_TO_ID = {name: i for i, name in enumerate(CLASSES)}
ID_TO_CLASS = {i: name for name, i in CLASS_TO_ID.items()}

KID_MATERIALS = ["Plastic bottle", "Aluminum can", "Trash/other", "Not sure"]
KID_LIQUIDS = ["Empty", "Some liquid", "Full", "Not sure"]
KID_BRANDS = ["Coca-Cola", "Sprite", "Dasani", "Pepsi", "Dr Pepper", "Other/unknown"]
KID_MATERIAL_MAP = {
    "Plastic bottle": "PET_bottle",
    "Aluminum can": "aluminum_can",
    "Trash/other": "trash_unknown",
    "Not sure": "trash_unknown",
}

# Ultralytics pose uses one kpt_shape for the whole dataset. EverGreen uses 10 global slots.
KEYPOINT_SCHEMA = [
    {"index": 0, "name": "cap_or_top_center", "pet": True, "can": True},
    {"index": 1, "name": "neck_left_or_top_rim_left", "pet": True, "can": True},
    {"index": 2, "name": "neck_right_or_top_rim_right", "pet": True, "can": True},
    {"index": 3, "name": "shoulder_left_or_side_left", "pet": True, "can": True},
    {"index": 4, "name": "shoulder_right_or_side_right", "pet": True, "can": True},
    {"index": 5, "name": "body_left_edge_or_bottom_rim_left", "pet": True, "can": True},
    {"index": 6, "name": "body_right_edge_or_bottom_rim_right", "pet": True, "can": True},
    {"index": 7, "name": "bottom_left_or_bottom_rim_center", "pet": True, "can": True},
    {"index": 8, "name": "bottom_right_pet_only", "pet": True, "can": False},
    {"index": 9, "name": "bottom_center_pet_only", "pet": True, "can": False},
]
KPT_SHAPE = [10, 3]
FLIP_IDX = [0, 2, 1, 4, 3, 6, 5, 8, 7, 9]

STATUS_ORDER = [
    "created", "video_saved", "kid_answer_saved", "frames_extracted", "admin_review_pending",
    "admin_approved", "annotation_pending", "annotated", "dataset_built", "trained", "tested", "exported",
]


def ensure_dirs() -> None:
    for d in ALL_DIRS:
        d.mkdir(parents=True, exist_ok=True)
    commands = LOGS_DIR / "commands_used.txt"
    if not commands.exists():
        commands.write_text("# Exact terminal commands used by EverGreen\n", encoding="utf-8")
    readme = PROJECT_DIR / "README.md"
    if not readme.exists():
        readme.write_text("EverGreen project data folder. Large files, annotations, datasets, runs, exports, and ZIPs are stored here.\n", encoding="utf-8")


def new_sample_id(prefix: str = "eg") -> str:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{stamp}_{uuid.uuid4().hex[:6]}"


def make_annotation_id(frame_id: str) -> str:
    return f"ann_{frame_id}"


def atomic_write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", delete=False, dir=str(path.parent), encoding="utf-8") as tmp:
        tmp.write(text)
        tmp_name = tmp.name
    Path(tmp_name).replace(path)
    return path


def atomic_write_json(path: Path, obj: dict) -> Path:
    return atomic_write_text(path, json.dumps(obj, indent=2, sort_keys=True))


def read_json(path: Path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def log_command(command: str) -> None:
    ensure_dirs()
    with open(LOGS_DIR / "commands_used.txt", "a", encoding="utf-8") as f:
        f.write(command.strip() + "\n")


def default_keypoints_for_class(class_label: str) -> list[dict]:
    out = []
    for schema in KEYPOINT_SCHEMA:
        visible = False
        if class_label == "PET_bottle":
            visible = schema["pet"]
        elif class_label == "aluminum_can":
            visible = schema["can"]
        out.append({
            "index": schema["index"], "name": schema["name"],
            "x": 0.5, "y": 0.5, "visibility": 0 if class_label == "trash_unknown" or not visible else 2,
        })
    return out
