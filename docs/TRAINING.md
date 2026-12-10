# Training workflow

## Use the supplied model pair

For kiosk inference, use the supplied raw and edge weights and the root launchers. No retraining is needed to run them. `scripts/predict.py` accepts a recorded video and returns both model reads and the combined review decision without writing to the event database.

## Prepare captured data in the training dashboard

1. Run `scripts/setup.sh`, or run `.venv/bin/python scripts/import_kiosk.py` after new kiosk captures.
2. Open `./run_pipeline.sh`. Admin Review shows imported throws with their material/brand metadata. Inspect the video, select useful frames, and approve the sample.
3. In Annotation, enter the object bounding box and applicable keypoints. Save each frame. The importer creates no annotations and selects no training frames automatically.
4. Dataset Builder creates a new version. A video's frames stay together in train, validation, or test. Use enough independently captured throws per class to populate all splits; one or two throws cannot provide three nonempty video-level splits.
5. Train in Training Lab, evaluate on held-out videos, inspect errors, and export the trained model or complete package.

The CLI exposes the same detection/pose workflow:

```bash
.venv/bin/python yolo_pipeline/scripts/run.py --help
.venv/bin/python yolo_pipeline/scripts/run.py build_dataset
.venv/bin/python yolo_pipeline/scripts/run.py train_detection --version dataset_v001 --device cpu
.venv/bin/python yolo_pipeline/scripts/run.py train_pose --version dataset_v001 --device cpu
```

These commands can run from the repository root. Dataset building requires saved annotations. Training downloads a YOLO11 starting checkpoint on first use; camera capture and inference with the supplied pair work offline after setup.

The dashboard's classes are `PET_bottle`, `aluminum_can`, and `trash_unknown`. Pose uses ten global keypoint slots. PET uses ten; cans use eight and leave the final two invisible. This schema is separate from the kiosk model class names.

## Retrain the kiosk segmentation pair

The original segmentation masks and original training run configurations for the supplied weights were not present in the selected folder. The repository cannot reproduce those trained checkpoints from collection labels alone.

To create a replacement pair, obtain human-verified instance masks for raw captures, preserve throw-level held-out splits, and generate edge-overlay inputs with the kiosk's exact `edge_overlay()` function. Train one segmentation model per input representation with the intended `Aluminum`/`PET Plastic` class mapping. Evaluate raw, edge, and combined decisions on held-out throws before replacing either shipped weight. Preserve calibration/review behavior and record model hashes and evaluation results together.

YOLO11 detection/pose weights from the dashboard have a different task and class mapping. Export them for their intended detector/pose use; do not rename them over the kiosk segmentation pair.

ONNX/NCNN export tools may require additional runtime packages or external tools. Install the format-specific dependencies in the virtual environment before selecting that export format.
