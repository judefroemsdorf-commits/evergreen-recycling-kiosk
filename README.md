# EverGreen: kiosk and dual-model pipeline

This repository contains the event kiosk, both trained raw/edge models, captured training data, databases, and the YOLO annotation/training dashboard. It was prepared from **EverGreen App copy**, the newest of the three located kiosk copies. See [handoff notes](docs/HANDOFF.md) for the source history, validation, and known data gaps.

## Clone and set up

Use Python **3.11** (recommended) or **3.12**, Git, and [Git LFS](https://git-lfs.com/). Allow about **2.7 GB** for the included assets, plus Python dependencies. Install Git LFS before cloning so the model weights and captures download correctly.

```bash
git lfs install
git clone https://github.com/Rsign1279/EverGreen-Stuff.git
cd EverGreen-Stuff
git lfs pull
EVERGREEN_PYTHON=python3.11 bash scripts/setup.sh
```

On macOS, install the prerequisites with `brew install git-lfs python@3.11`. On Linux, use your distribution's Git LFS and Python 3.11/3.12 packages. Linux setup installs CPU PyTorch wheels. For CUDA, follow [PyTorch's installation instructions](https://pytorch.org/get-started/locally/) and keep torch/torchvision compatible.

Setup creates `.venv`, installs pinned dependencies, checks both databases and model checksums, and registers the included captures in the training dashboard for human review. It does not retrain or replace the supplied models.

## Run

```bash
./run_kiosk.sh       # http://localhost:8501
./run_pipeline.sh    # http://localhost:8502 (use another terminal)
```

The apps use different ports and work when launched from any directory. Stop each with Ctrl+C. Run the kiosk locally on the computer connected to the camera; browser hosting does not forward a visitor's webcam to OpenCV.

The kiosk opens at a Public/Developer mode selector. Developer mode provides Training, Live AI Test, and the human review queue. Public mode uses the same dual-model inference with a simpler visitor display. Select the receiving machine's camera in the app. macOS users may need to allow their terminal under System Settings → Privacy & Security → Camera.

## Check the handoff

```bash
.venv/bin/python scripts/verify.py --full --inference
.venv/bin/python -m unittest discover -s tests -v
```

The first command checks all immutable asset hashes, verifies the working databases' SQLite integrity, and runs both trained models on a recorded frame. Databases change during normal use, so their original hashes are recorded for provenance rather than enforced after collection/import. The tests use temporary databases and synthetic images; they do not change the included event data. GitHub Actions also checks UI startup, dataset building, and inference with both shipped weights.

To run the ensemble on your own capture without a camera:

```bash
.venv/bin/python scripts/predict.py --image /path/to/frame.jpg
.venv/bin/python scripts/predict.py --video /path/to/throw.mp4 --output work/prediction.json
```

The JSON includes raw/edge predictions, the ensemble vote share, detection rate, and review flag. A vote share is agreement among detected classes; it is not a calibrated probability or measured accuracy.

## Train and improve

Setup imports up to 12 evenly spaced raw frames per recorded training session. Re-run the import after collecting more data:

```bash
.venv/bin/python scripts/import_kiosk.py
```

In the dashboard, use **Admin Review → select useful frames → Annotation → Dataset Builder → Training Lab → Export Package**. Re-importing preserves frame selections and review decisions. Frames from a single throw stay in one train/validation/test split.

The included kiosk weights are **YOLO26s segmentation models**, one trained for raw frames and one for the kiosk's green Canny-edge overlay. The training dashboard currently builds **YOLO11 detection and pose datasets** with three classes. It is a separate annotation/training workflow: its output is not a drop-in replacement for the two kiosk segmentation weights. The captured brand/material labels do not contain human segmentation masks. See [training details](docs/TRAINING.md) before retraining or replacing weights.

## Files and storage

```text
event_kiosk/       kiosk app, models, original databases, training/live captures
yolo_pipeline/     annotation dashboard, CLI, dataset builder, training/export tools
scripts/           setup, integrity check, capture import, headless prediction
data/              asset checksums, source provenance, historical data inventory
docs/              handoff guide, training guide, original specifications and guides
tests/             isolated regression and UI tests
```

Model weights, images, video, databases, and Word specifications use Git LFS. GitHub's Download ZIP may contain LFS pointers; use `git clone` and `git lfs pull`. The source provenance lists every substantive file from the selected copy. OS caches, compiled Python caches, the nested Git administration folder, and the previous computer's camera selection are omitted.

Both apps write to their included data directories by default. To keep a separate runtime workspace, set `EVERGREEN_KIOSK_DATA_DIR` and `EVERGREEN_PROJECT_DIR` to writable absolute directories before launching. A new kiosk directory starts with an empty event database; models still load from this repository. Back up the runtime folders before an event.

No project-wide license was added during this handoff. Existing third-party model and library licenses still apply.

## Browser demo (Vercel)

`web_demo/` is a static page that runs the trash-can detector in the visitor's own
browser (ONNX Runtime Web), with their webcam, an uploaded photo, or two sample pictures.
Nothing is uploaded. `vercel.json` tells Vercel to serve that folder, so importing this
repository into Vercel deploys the demo with no build step. To refresh the browser model
after retraining, export `event_kiosk/models/evergreen_trashcan.pt` to ONNX (640 px) and
replace `web_demo/evergreen_trashcan.onnx`.

### Saving camera footage and the admin panel

`web_demo/admin.html` is a password-protected staff page. Signing in lists the saved
recordings, with downloads and Delete for each, and has a switch "Recording on this
device". Turn that switch on only on the kiosk device: from then on the detector page
records whenever the camera is running, shows a red recording notice, and saves three
files to the site when the camera is stopped (and every 5 minutes during a long session):

- `<time>_raw` - the camera video exactly as it came in
- `<time>_boxes` - the same video with the model's boxes drawn on it (it shows the
  frames the model actually looked at, so it is choppier than the raw video)
- `<time>_predictions.json` - what the model guessed: a summary for the whole video
  (for PET Plastic, Aluminum and Other: share of frames it was seen in, most at once,
  number of boxes, average confidence) and every analysed frame with its time, counts
  and each box's guess, confidence and position

The admin page shows the summary next to each recording and can also download the
guesses as a spreadsheet (CSV, one row per frame). Devices without the switch are
never recorded.

One-time setup in the Vercel project:

1. Storage -> Create -> Blob, access **Private**, and tick
   "Add a read-write token env var to this connection".
2. Settings -> Environment Variables -> add `ADMIN_PASSWORD` (a long password of your own).
3. Redeploy.

The server code is in `api/` (sign-in, upload token, list, download, delete) and
`lib/auth.js`. Recordings are stored in the private Blob store under `recordings/`
and can only be read through the signed-in admin page.
