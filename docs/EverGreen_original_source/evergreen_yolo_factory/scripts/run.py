#!/usr/bin/env python3
"""EverGreen CLI — terminal commands that mirror the Streamlit pages."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

# Ensure the project root is on the path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evergreen.constants import ensure_dirs, init_db  # noqa: E402 (after sys.path)


def _init():
    ensure_dirs()
    from evergreen.database import init_db
    init_db()


def cmd_build_dataset(args):
    _init()
    from evergreen.dataset_builder import build_yolo_datasets
    result = build_yolo_datasets(
        split_ratios=(args.train_r, args.val_r, args.test_r),
        seed=args.seed,
    )
    if "error" in result:
        print(f"ERROR: {result['error']}")
        sys.exit(1)
    print(f"Dataset built: {result['version']}")
    print(f"  Detection: {result['detection_stats']}")
    print(f"  Pose:      {result['pose_stats']}")


def cmd_train_detection(args):
    _init()
    from evergreen.yolo_trainer import train_yolo
    result = train_yolo(
        mode="detection",
        data_yaml=args.yaml or _latest_yaml("detection"),
        model_size=args.model_size,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        device=args.device,
        status_callback=print,
    )
    _print_train_result(result)


def cmd_train_pose(args):
    _init()
    from evergreen.yolo_trainer import train_yolo
    result = train_yolo(
        mode="pose",
        data_yaml=args.yaml or _latest_yaml("pose"),
        model_size=args.model_size,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        device=args.device,
        status_callback=print,
    )
    _print_train_result(result)


def _print_train_result(result):
    if "error" in result:
        print(f"ERROR: {result['error']}")
        sys.exit(1)
    print(f"Run ID: {result['run_id']}")
    print(f"Best weights: {result['best_pt']}")
    print(f"Command used: {result['command']}")


def cmd_validate(args):
    _init()
    from evergreen.yolo_trainer import validate_yolo
    result = validate_yolo(args.model, args.yaml, split=args.split, device=args.device)
    if "error" in result:
        print(f"ERROR: {result['error']}")
        sys.exit(1)
    print(f"mAP50:    {result.get('map50', 0):.4f}")
    print(f"mAP50-95: {result.get('map50_95', 0):.4f}")
    print(f"Per class: {result.get('per_class', {})}")


def cmd_test(args):
    args.split = "test"
    cmd_validate(args)


def cmd_predict(args):
    _init()
    from evergreen.yolo_trainer import predict_video
    result = predict_video(args.model, args.video, conf_threshold=args.conf, device=args.device, status_callback=print)
    if "error" in result:
        print(f"ERROR: {result['error']}")
        sys.exit(1)
    print(f"Early: {result['early_class']} ({result['early_conf']:.0%}) → {result['early_decision']}")
    print(f"Final: {result['final_class']} ({result['final_conf']:.0%}) → {result['final_decision']}")
    print(f"Total frames analysed: {result['total_frames']}")


def cmd_export(args):
    _init()
    from evergreen.yolo_trainer import export_model
    result = export_model(args.model, args.formats, device=args.device)
    if "error" in result:
        print(f"ERROR: {result['error']}")
        sys.exit(1)
    for fmt, path in result.items():
        print(f"{fmt}: {path}")


def cmd_edge_features(args):
    _init()
    from evergreen.edge_extractor import extract_all_edge_features
    out = extract_all_edge_features()
    print(f"Edge features saved to: {out}")


def cmd_train_edge_classifier(args):
    _init()
    from evergreen.edge_classifier import train_edge_classifier
    result = train_edge_classifier()
    if "error" in result:
        print(f"ERROR: {result['error']}")
        sys.exit(1)
    print(f"Edge classifier saved to: {result['model_path']}")
    import json
    print(json.dumps(result["report"], indent=2))


def cmd_export_zip(args):
    _init()
    from evergreen.exporter import build_export_zip, get_zip_size_mb
    out = build_export_zip(include_videos=getattr(args, "include_videos", False), tag="cli")
    print(f"ZIP: {out}  ({get_zip_size_mb(out):.1f} MB)")


def _latest_yaml(task: str) -> str:
    from evergreen.constants import YOLO_VERSIONS_DIR
    yamls = sorted(YOLO_VERSIONS_DIR.glob(f"*/{task}/data.yaml"))
    if not yamls:
        print(f"No {task} dataset found. Build one first: python scripts/run.py build_dataset")
        sys.exit(1)
    return str(yamls[-1])


def main():
    parser = argparse.ArgumentParser(prog="run.py", description="EverGreen CLI")
    sub = parser.add_subparsers(dest="command")

    # build_dataset
    p = sub.add_parser("build_dataset")
    p.add_argument("--train_r", type=float, default=0.70)
    p.add_argument("--val_r",   type=float, default=0.15)
    p.add_argument("--test_r",  type=float, default=0.15)
    p.add_argument("--seed",    type=int,   default=42)

    # train_detection / train_pose (shared args)
    for cmd_name in ("train_detection", "train_pose"):
        p = sub.add_parser(cmd_name)
        p.add_argument("--version", default=None, help="Dataset version (auto-selects latest if omitted)")
        p.add_argument("--yaml",    default=None, help="Path to data.yaml (overrides --version)")
        p.add_argument("--model_size", default="nano", choices=["nano", "small", "medium"])
        p.add_argument("--epochs",  type=int, default=50)
        p.add_argument("--imgsz",   type=int, default=640)
        p.add_argument("--batch",   type=int, default=8)
        p.add_argument("--patience",type=int, default=20)
        p.add_argument("--device",  default="cpu")

    # validate / test
    for cmd_name in ("validate", "test"):
        p = sub.add_parser(cmd_name)
        p.add_argument("--model",  required=True)
        p.add_argument("--yaml",   required=True)
        p.add_argument("--split",  default="val" if cmd_name == "validate" else "test")
        p.add_argument("--device", default="cpu")

    # predict
    p = sub.add_parser("predict")
    p.add_argument("--model",  required=True)
    p.add_argument("--video",  required=True)
    p.add_argument("--conf",   type=float, default=0.25)
    p.add_argument("--device", default="cpu")

    # export
    p = sub.add_parser("export")
    p.add_argument("--model",   required=True)
    p.add_argument("--formats", nargs="+", default=["onnx"])
    p.add_argument("--device",  default="cpu")

    # edge_features / train_edge_classifier / export_zip
    sub.add_parser("edge_features")
    sub.add_parser("train_edge_classifier")
    sub.add_parser("export_zip")

    args = parser.parse_args()
    dispatch = {
        "build_dataset":        cmd_build_dataset,
        "train_detection":      cmd_train_detection,
        "train_pose":           cmd_train_pose,
        "validate":             cmd_validate,
        "test":                 cmd_test,
        "predict":              cmd_predict,
        "export":               cmd_export,
        "edge_features":        cmd_edge_features,
        "train_edge_classifier":cmd_train_edge_classifier,
        "export_zip":           cmd_export_zip,
    }
    if args.command not in dispatch:
        parser.print_help()
        sys.exit(1)
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
