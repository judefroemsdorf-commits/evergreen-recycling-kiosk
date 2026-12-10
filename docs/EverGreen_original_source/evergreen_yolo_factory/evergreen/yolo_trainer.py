from __future__ import annotations
from pathlib import Path
from datetime import datetime
import json
import shutil
import subprocess
import tempfile
import cv2
import numpy as np

from .constants import TRAINING_RUNS_DIR, EXPORTS_DIR, CLASSES, ensure_dirs, log_command
from .database import create_training_run, finish_training_run, update_sample_status


def _model_name(mode: str, model_size: str) -> str:
    suffix = {"nano": "n", "small": "s", "medium": "m"}.get(model_size, "n")
    if mode in ("pose", "keypoint"):
        return f"yolo11{suffix}-pose.pt"
    return f"yolo11{suffix}.pt"


def _run_id(mode: str, model_size: str) -> str:
    return f"evergreen_{mode}_{model_size}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def train_yolo(mode: str, data_yaml: str, model_size: str = "nano", epochs: int = 50, imgsz: int = 640,
               batch: int = 8, patience: int = 20, device: str = "cpu", run_name: str | None = None,
               status_callback=None) -> dict:
    ensure_dirs()
    try:
        from ultralytics import YOLO
    except Exception as e:
        return {"error": f"Ultralytics is not installed/importable: {e}"}
    run_id = run_name or _run_id(mode, model_size)
    model = _model_name(mode, model_size)
    command = (
        f"yolo {'pose' if mode == 'pose' else 'detect'} train model={model} data={data_yaml} "
        f"epochs={epochs} imgsz={imgsz} batch={batch} patience={patience} device={device} "
        f"project={TRAINING_RUNS_DIR} name={run_id}"
    )
    log_command(command)
    create_training_run(run_id, mode, _dataset_version_from_yaml(data_yaml), command)
    if status_callback:
        status_callback(command)
    try:
        y = YOLO(model)
        y.train(data=data_yaml, epochs=int(epochs), imgsz=int(imgsz), batch=int(batch), patience=int(patience),
                device=device, project=str(TRAINING_RUNS_DIR), name=run_id, exist_ok=True)
        run_dir = TRAINING_RUNS_DIR / run_id
        best = run_dir / "weights" / "best.pt"
        last = run_dir / "weights" / "last.pt"
        metrics = run_dir / "results.csv"
        finish_training_run(run_id, "completed", str(best), str(last), str(metrics), "")
        return {"run_id": run_id, "best_pt": str(best), "last_pt": str(last), "metrics_path": str(metrics), "command": command}
    except Exception as e:
        finish_training_run(run_id, "crashed", notes=str(e))
        return {"error": str(e), "command": command}


def _dataset_version_from_yaml(data_yaml: str) -> str:
    p = Path(data_yaml)
    for part in p.parts:
        if part.startswith("dataset_v"):
            return part
    return "unknown"


def validate_yolo(model_path: str, yaml_path: str, split: str = "val", imgsz: int = 640, device: str = "cpu") -> dict:
    ensure_dirs()
    try:
        from ultralytics import YOLO
        model = YOLO(model_path)
        res = model.val(data=yaml_path, split=split, imgsz=int(imgsz), device=device)
        metrics = {"split": split}
        # Detection metrics are usually under .box; pose metrics under .pose.
        box = getattr(res, "box", None)
        pose = getattr(res, "pose", None)
        src = pose if pose is not None and hasattr(pose, "map50") else box
        if src is not None:
            metrics["map50"] = float(getattr(src, "map50", 0.0))
            metrics["map50_95"] = float(getattr(src, "map", 0.0))
        names = getattr(res, "names", {i: c for i, c in enumerate(CLASSES)})
        maps = getattr(src, "maps", []) if src is not None else []
        per = {}
        for i, v in enumerate(maps):
            per[str(names.get(i, i))] = float(v)
        metrics["per_class"] = per
        return metrics
    except Exception as e:
        return {"error": str(e)}


def _best_detection(result):
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return None
    confs = boxes.conf.detach().cpu().numpy()
    idx = int(np.argmax(confs))
    cls_id = int(boxes.cls[idx].detach().cpu().item())
    conf = float(confs[idx])
    xyxy = boxes.xyxy[idx].detach().cpu().numpy().tolist()
    kpts = []
    if getattr(result, "keypoints", None) is not None and result.keypoints is not None and len(result.keypoints) > idx:
        try:
            data = result.keypoints.data[idx].detach().cpu().numpy().tolist()
            kpts = data
        except Exception:
            kpts = []
    return {"class_id": cls_id, "class_name": CLASSES[cls_id] if cls_id < len(CLASSES) else str(cls_id), "confidence": conf, "bbox_xyxy": xyxy, "keypoints": kpts}


def _vote(votes: list[dict]) -> tuple[str, float]:
    if not votes:
        return "trash_unknown", 0.0
    scores = {c: 0.0 for c in CLASSES}
    counts = {c: 0 for c in CLASSES}
    for v in votes:
        c = v.get("class_name", "trash_unknown")
        scores[c] = scores.get(c, 0.0) + float(v.get("confidence", 0))
        counts[c] = counts.get(c, 0) + 1
    best = max(scores, key=scores.get)
    conf = scores[best] / max(1, sum(counts.values()))
    return best, float(conf)


def predict_video(model_path: str, video_path: str, conf_threshold: float = 0.25, device: str = "cpu", status_callback=None) -> dict:
    ensure_dirs()
    try:
        from ultralytics import YOLO
        model = YOLO(model_path)
    except Exception as e:
        return {"error": f"Could not load YOLO model: {e}"}
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {"error": f"Could not open video: {video_path}"}
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    votes = []
    frame_i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        try:
            results = model.predict(frame, conf=conf_threshold, device=device, verbose=False)
            det = _best_detection(results[0]) if results else None
        except Exception as e:
            cap.release()
            return {"error": str(e)}
        if det:
            det["frame"] = frame_i
            votes.append(det)
        if status_callback and frame_i % 10 == 0:
            status_callback(f"Analysed frame {frame_i}/{total}")
        frame_i += 1
    cap.release()
    if not votes:
        return {"early_class": "trash_unknown", "early_conf": 0.0, "early_decision": "uncertain_review", "final_class": "trash_unknown", "final_conf": 0.0, "final_decision": "uncertain_manual_review", "total_frames": frame_i, "frame_votes": []}
    early_votes = [v for v in votes if v["frame"] <= min(8, max(3, int(0.25 * max(1, frame_i))))]
    late_start = int(frame_i * 0.70)
    late_votes = [v for v in votes if v["frame"] >= late_start]
    early_cls, early_conf = _vote(early_votes)
    final_cls, final_conf = _vote(votes if not late_votes else late_votes + votes)
    early_decision = "high_confidence_prepare_gate" if early_conf >= 0.85 else "moderate_keep_watching" if early_conf >= 0.60 else "uncertain_review"
    final_decision = "accept" if final_conf >= 0.80 else "accept_flag_review" if final_conf >= 0.60 else "uncertain_manual_review"
    return {"early_class": early_cls, "early_conf": early_conf, "early_decision": early_decision, "final_class": final_cls, "final_conf": final_conf, "final_decision": final_decision, "total_frames": frame_i, "frame_votes": votes}


def export_model(model_path: str, formats: list[str], imgsz: int = 640, device: str = "cpu") -> dict:
    ensure_dirs()
    try:
        from ultralytics import YOLO
        model = YOLO(model_path)
        out = {}
        for fmt in formats:
            log_command(f"yolo export model={model_path} format={fmt} imgsz={imgsz} device={device}")
            exported = model.export(format=fmt, imgsz=int(imgsz), device=device)
            exp_path = Path(exported) if exported else Path(model_path).with_suffix(f".{fmt}")
            out[fmt] = str(exp_path)
            try:
                if exp_path.exists():
                    target = EXPORTS_DIR / exp_path.name
                    if exp_path.resolve() != target.resolve():
                        if exp_path.is_dir():
                            if target.exists(): shutil.rmtree(target)
                            shutil.copytree(exp_path, target)
                        else:
                            shutil.copy2(exp_path, target)
                        out[fmt] = str(target)
            except Exception:
                pass
        return out
    except Exception as e:
        return {"error": str(e)}
