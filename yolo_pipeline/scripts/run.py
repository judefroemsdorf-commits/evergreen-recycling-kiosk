#!/usr/bin/env python3
from __future__ import annotations
import argparse, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from evergreen.constants import ensure_dirs, YOLO_VERSIONS_DIR
from evergreen.database import init_db


def main():
    ensure_dirs(); init_db()
    p = argparse.ArgumentParser("EverGreen CLI")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build_dataset"); b.add_argument("--train_r", type=float, default=0.70); b.add_argument("--val_r", type=float, default=0.15); b.add_argument("--test_r", type=float, default=0.15); b.add_argument("--seed", type=int, default=42)
    for name in ("train_detection", "train_pose"):
        t = sub.add_parser(name); t.add_argument("--version", default="dataset_v001"); t.add_argument("--model_size", choices=["nano","small","medium"], default="nano"); t.add_argument("--epochs", type=int, default=100); t.add_argument("--imgsz", type=int, default=640); t.add_argument("--batch", type=int, default=8); t.add_argument("--patience", type=int, default=20); t.add_argument("--device", default="cpu")
    v = sub.add_parser("validate"); v.add_argument("--model", required=True); v.add_argument("--yaml", required=True); v.add_argument("--split", default="val"); v.add_argument("--imgsz", type=int, default=640); v.add_argument("--device", default="cpu")
    te = sub.add_parser("test"); te.add_argument("--model", required=True); te.add_argument("--yaml", required=True); te.add_argument("--imgsz", type=int, default=640); te.add_argument("--device", default="cpu")
    pr = sub.add_parser("predict"); pr.add_argument("--model", required=True); pr.add_argument("--video", required=True); pr.add_argument("--conf", type=float, default=0.25); pr.add_argument("--device", default="cpu")
    ex = sub.add_parser("export"); ex.add_argument("--model", required=True); ex.add_argument("--formats", nargs="+", default=["onnx"]); ex.add_argument("--imgsz", type=int, default=640); ex.add_argument("--device", default="cpu")
    z = sub.add_parser("export_zip"); z.add_argument("--no_videos", action="store_true"); z.add_argument("--tag", default="complete")
    ef = sub.add_parser("edge_features")
    ec = sub.add_parser("train_edge_classifier")
    a = p.parse_args()
    if a.cmd == "build_dataset":
        from evergreen.dataset_builder import build_yolo_datasets; print(build_yolo_datasets((a.train_r,a.val_r,a.test_r), a.seed, True))
    elif a.cmd in ("train_detection","train_pose"):
        from evergreen.yolo_trainer import train_yolo
        mode = "detection" if a.cmd == "train_detection" else "pose"
        yaml_path = YOLO_VERSIONS_DIR / a.version / mode / "data.yaml"
        print(train_yolo(mode, str(yaml_path), a.model_size, a.epochs, a.imgsz, a.batch, a.patience, a.device, None, print))
    elif a.cmd in ("validate", "test"):
        from evergreen.yolo_trainer import validate_yolo; print(validate_yolo(a.model, a.yaml, "test" if a.cmd == "test" else a.split, a.imgsz, a.device))
    elif a.cmd == "predict":
        from evergreen.yolo_trainer import predict_video; print(predict_video(a.model, a.video, a.conf, a.device, print))
    elif a.cmd == "export":
        from evergreen.yolo_trainer import export_model; print(export_model(a.model, a.formats, a.imgsz, a.device))
    elif a.cmd == "export_zip":
        from evergreen.exporter import build_export_zip, get_zip_size_mb; out = build_export_zip(not a.no_videos, a.tag); print(f"{out} ({get_zip_size_mb(out):.1f} MB)")
    elif a.cmd == "edge_features":
        from evergreen.edge_extractor import extract_all_edge_features; print(extract_all_edge_features())
    elif a.cmd == "train_edge_classifier":
        from evergreen.edge_classifier import train_edge_classifier; print(train_edge_classifier())

if __name__ == "__main__": main()
