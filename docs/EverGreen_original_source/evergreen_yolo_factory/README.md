# EverGreen YOLO Training Factory — Reload-Safe Complete Starter

This project upgrades EverGreen from simple image classification into a complete object detection + pose/keypoint training factory for a controlled side-view recycling chute.

## Classes

1. `PET_bottle`
2. `aluminum_can`
3. `trash_unknown`

## Important design choice

Ultralytics pose datasets use one dataset-wide `kpt_shape`, so EverGreen uses **10 global keypoint slots**. PET uses all 10. Aluminum cans use the first 8 and leave the last 2 as missing. Trash can be bounding-box only.

## Reload/failure-safe storage

Streamlit reruns often, so important data is not stored only in `st.session_state`.

- Large files: `projects/evergreen_v1/raw_videos`, `frames`, `yolo_dataset_versions`, `training_runs`, `exports`
- Metadata: `projects/evergreen_v1/evergreen.db` SQLite database
- Backups: JSON annotations in `projects/evergreen_v1/annotations`
- Commands: `projects/evergreen_v1/logs/commands_used.txt`

## Install and run

Use Python 3.11 when possible. On your Mac, this avoids the Anaconda/Streamlit path issue:

```bash
cd ~/Downloads/evergreen_yolo_factory_complete
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

If a previous Streamlit is stuck:

```bash
pkill -f streamlit
```

## App pages

- Kid Collection — upload short falling video and answer only kid-friendly questions
- Admin Review — approve/reject sample, select frames, keep blurry frames as evidence
- Annotation — bbox + pose/keypoints with permanent SQLite/JSON save
- Dataset Builder — detection + pose YOLO datasets with video-level split
- Training Lab — train, validate, test, predict, export
- Resume Work — continue where you left off
- Export Package — download one complete ZIP

## Terminal commands

Build dataset:

```bash
python scripts/run.py build_dataset --train_r 0.70 --val_r 0.15 --test_r 0.15 --seed 42
```

Train detection:

```bash
python scripts/run.py train_detection --version dataset_v001 --model_size nano --epochs 100 --imgsz 640 --batch 8 --patience 20 --device cpu
```

Train pose:

```bash
python scripts/run.py train_pose --version dataset_v001 --model_size nano --epochs 100 --imgsz 640 --batch 8 --patience 20 --device cpu
```

Validate:

```bash
python scripts/run.py validate --model projects/evergreen_v1/training_runs/RUN_NAME/weights/best.pt --yaml projects/evergreen_v1/yolo_dataset_versions/dataset_v001/detection/data.yaml --split val --device cpu
```

Test honestly on held-out videos:

```bash
python scripts/run.py test --model projects/evergreen_v1/training_runs/RUN_NAME/weights/best.pt --yaml projects/evergreen_v1/yolo_dataset_versions/dataset_v001/detection/data.yaml --device cpu
```

Predict new falling video:

```bash
python scripts/run.py predict --model projects/evergreen_v1/training_runs/RUN_NAME/weights/best.pt --video path/to/new_video.mp4 --conf 0.25 --device cpu
```

Export:

```bash
python scripts/run.py export --model projects/evergreen_v1/training_runs/RUN_NAME/weights/best.pt --formats onnx ncnn --device cpu
```

Edge features and optional classifier:

```bash
python scripts/run.py edge_features
python scripts/run.py train_edge_classifier
```

Final ZIP:

```bash
python scripts/run.py export_zip
```

## Accuracy rule

Do not promise 99% accuracy. Real accuracy must come from the held-out test split with sample_ids/videos never used during training. The dataset builder splits by video/sample_id, not by frame.

## Physical safety rule

Early prediction can prepare the sorter gate, but final sorting/crushing should happen only after late-frame final confirmation.
