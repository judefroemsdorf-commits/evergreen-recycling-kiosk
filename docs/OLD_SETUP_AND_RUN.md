# EverGreen Amazeum — Complete Setup & Run Guide
### From zero to fully running, start to finish

---

## THE COMPLETE FILE STRUCTURE

```
~/Documents/EverGreen_Amazeum/
│
├── SETUP_AND_RUN.md          ← YOU ARE HERE
├── README.md                 ← quick reference
│
├── event_kiosk/              ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
│   ├── event_kiosk.py            The Amazeum live event app.
│   └── run_kiosk.sh              Kids throw items → camera
│                                 captures → AI analyzes frames
│                                 → kid types brand → saved to DB
│
├── yolo_pipeline/            ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
│   ├── app.py                    The training dashboard.
│   ├── requirements.txt          All Python dependencies.
│   ├── projects/                 Your datasets + trained models
│   │                             live here (auto-created).
│   ├── evergreen/                Core engine modules:
│   │   ├── annotation_utils.py     Draw/save bounding boxes
│   │   ├── constants.py            App-wide settings
│   │   ├── database.py             SQLite data layer
│   │   ├── dataset_builder.py      Compile YOLO datasets
│   │   ├── edge_classifier.py      Classify by edge features
│   │   ├── edge_extractor.py       Canny edge detection
│   │   ├── exporter.py             Export trained models
│   │   ├── video_processor.py      Frame extraction
│   │   ├── yolo_trainer.py         YOLO training wrapper
│   │   └── pages/                7 Streamlit page modules:
│   │       ├── page_kid_collection.py   Upload source videos
│   │       ├── page_annotation.py       Draw bounding boxes
│   │       ├── page_admin_review.py     Approve/reject labels
│   │       ├── page_dataset_builder.py  Build YOLO dataset
│   │       ├── page_training_lab.py     Run training
│   │       ├── page_resume.py           Resume training
│   │       └── page_export.py           Export model weights
│   └── scripts/
│
├── HiggsFieldStudio/         ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
│   ├── Package.swift             The macOS desktop app.
│   ├── Package.resolved          Open Package.swift in Xcode.
│   ├── HiggsFieldStudio/         102 Swift source files
│   │   ├── App/                  Entry point + dependency wiring
│   │   ├── Features/             Camera, Recording, Inference,
│   │   │                         Library, Results, History,
│   │   │                         Settings
│   │   ├── Models/               Data models
│   │   ├── Services/             Camera, API, DB, Upload, etc.
│   │   └── Shared/               UI components + utilities
│   ├── HiggsFieldStudioTests/    Unit tests
│   └── HiggsFieldStudioUITests/  UI tests
│
└── docs/                     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    ├── higgsfield_studio_architecture.docx
    ├── higgsfield_studio_execution_spec.docx
    ├── higgsfield_studio_spec_part1_repo_order_specs_models.docx
    ├── higgsfield_studio_spec_part2_contracts_db_api_ui.docx
    ├── higgsfield_studio_spec_part3_pipeline_concurrency_tests_milestones.docx
    └── EverGreen_original_source/   Original backup (untouched)
```

---

# PART 1 — ONE-TIME SETUP
### Do this once, before anything else.

---

## Step 1 — Install Python dependencies

Open Terminal. Paste this entire block and press Return:

```bash
pip install \
  streamlit \
  ultralytics \
  opencv-python-headless \
  numpy \
  pandas \
  PyYAML \
  Pillow \
  scikit-learn \
  joblib \
  matplotlib \
  --break-system-packages
```

Wait for it to finish (2–5 minutes). You'll see a success message at the end.

---

## Step 2 — Install Xcode (for HiggsField Studio only)

If you want to build the macOS app, open the App Store, search "Xcode", and install it.
This is a large download (~10 GB) — do it on WiFi, not event-day morning.

You do NOT need Xcode to run the kiosk or the training dashboard.

---

## Step 3 — Verify setup

```bash
python3 -c "import streamlit, cv2, ultralytics; print('All good!')"
```

If it prints `All good!` you're ready.

---

# PART 2 — EVENT DAY (AMAZEUM)
### Run the live kiosk. Kids throw things, AI analyzes them.

---

## Step 4 — Start the kiosk

Open Terminal. Paste:

```bash
bash ~/Documents/EverGreen_Amazeum/event_kiosk/run_kiosk.sh
```

Terminal will print:
```
Starting Evergreen Kiosk...
Open your browser to: http://localhost:8501
```

---

## Step 5 — Open the browser

Open Chrome or Safari. Go to:
```
http://localhost:8501
```

Press **⌘⇧F** to go full screen.

---

## Step 6 — Point the camera

Make sure your webcam is plugged in and pointing at the bin.
The kiosk uses Camera 0 (first detected camera) by default.

---

## Step 7 — Run the kiosk (per kid, repeats automatically)

Each kid goes through this flow — it resets itself each time:

```
┌─────────────────────────────────────────────────────┐
│  SCREEN 1 — READY                                   │
│  Big green button: "CAPTURE THROW"                  │
│  Staff presses it when the kid steps up.            │
└────────────────────┬────────────────────────────────┘
                     ↓
┌─────────────────────────────────────────────────────┐
│  SCREEN 2 — RECORDING (4 seconds, auto)             │
│  Live camera feed shown on screen.                  │
│  Kid throws item into bin during this window.       │
│  Progress bar counts down. No buttons needed.       │
└────────────────────┬────────────────────────────────┘
                     ↓
┌─────────────────────────────────────────────────────┐
│  SCREEN 3 — PROCESSING (instant)                   │
│  AI extracts edges + scores sharpness on every      │
│  frame. Progress bar fills up. Auto-advances.       │
└────────────────────┬────────────────────────────────┘
                     ↓
┌─────────────────────────────────────────────────────┐
│  SCREEN 4 — WHAT THE AI SEES                        │
│  Shows 8 frames with green edge overlays.           │
│  Graph shows sharpness across the throw.            │
│  Kid sees: "Sharp ✓" or "Blurry (fast motion)"      │
│  Staff scrolls through with kid, then clicks:       │
│  "LABEL THIS THROW →"                               │
└────────────────────┬────────────────────────────────┘
                     ↓
┌─────────────────────────────────────────────────────┐
│  SCREEN 5 — LABEL                                   │
│  Kid picks: PET Bottle or Aluminum Can              │
│  Kid types brand on keyboard (Coca-Cola, Pepsi...)  │
│  Clicks "ADD TO DATASET" — saved instantly.         │
└────────────────────┬────────────────────────────────┘
                     ↓
┌─────────────────────────────────────────────────────┐
│  SCREEN 6 — DASHBOARD                               │
│  Shows dataset balance: how many of each type.      │
│  AI recommends what to collect next.                │
│  Staff clicks "Ready to Close →" (bottom right)     │
│  → Resets to Screen 1 for next kid.                 │
└─────────────────────────────────────────────────────┘
```

---

## Step 8 — After the event

All data is saved to:
```
~/Documents/EverGreen_Amazeum/event_kiosk/event_dataset.db
```

This is a SQLite database. Every throw is a row: brand, item type, frame count, sharpness scores, timestamps.

Stop the kiosk: press **Ctrl+C** in Terminal.

---

# PART 3 — AFTER THE EVENT (TRAINING)
### Take the collected data and train an AI model.

---

## Step 9 — Start the training dashboard

```bash
cd ~/Documents/EverGreen_Amazeum/yolo_pipeline
streamlit run app.py
```

Opens at `http://localhost:8501`

---

## Step 10 — Work through the 7 pages in order

Navigate using the sidebar. Go left to right:

### Page 1 — Kid Collection
Upload the source videos from the event (or they may already be in `projects/`).
This is your raw footage — each throw.

### Page 2 — Annotation
Draw bounding boxes around the items in each frame.
Click and drag to draw a box. Select the class (PET Bottle / Aluminum Can).
Save each annotation. Work through all frames.

### Page 3 — Admin Review
Every annotation from Page 2 shows up here.
Click **Approve** (green) or **Reject** (red) for each one.
Only approved annotations go into the training dataset.
This is your quality gate — bad boxes get thrown out here.

### Page 4 — Dataset Builder
Click **Build Dataset**.
Takes all approved annotations and compiles them into a YOLO-formatted dataset:
- `projects/datasets/your_dataset/images/train/`
- `projects/datasets/your_dataset/images/val/`
- `projects/datasets/your_dataset/labels/train/`
- `projects/datasets/your_dataset/labels/val/`
- `data.yaml` (class definitions)

Shows you class distribution — make sure PET Bottle and Aluminum Can counts are roughly equal.

### Page 5 — Training Lab
Select your dataset. Choose a YOLO model size:
- **YOLOv8n** — fastest, smallest, good for demo
- **YOLOv8s** — balanced
- **YOLOv8m** — most accurate, slowest

Set epochs (50 is a good start). Click **Start Training**.
Training progress shows live. On a Mac, expect 10–30 minutes depending on dataset size.
Trained weights save to `projects/runs/train/your_run/weights/best.pt`

### Page 6 — Resume
If training was interrupted (laptop closed, crash), come here.
Pick the interrupted run and click **Resume**. Continues from last checkpoint.

### Page 7 — Export
Pick your trained run. Export to:
- **ONNX** — use in any language, any platform
- **CoreML** — use directly in the macOS HiggsField Studio app
- **PyTorch (.pt)** — use with Python

Click **Export**. File saves to `projects/runs/train/your_run/weights/`

---

# PART 4 — HIGGSFIELD STUDIO (macOS APP)
### The professional desktop app for recording + AI inference.

---

## Step 11 — Open in Xcode

```bash
open ~/Documents/EverGreen_Amazeum/HiggsFieldStudio/Package.swift
```

Xcode opens. It will say "Resolving package dependencies" — wait ~30 seconds.

---

## Step 12 — Set your signing team

1. Click the blue **HiggsFieldStudio** project in the left sidebar
2. Click the **HiggsFieldStudio** target
3. Go to **Signing & Capabilities** tab
4. Under **Team**: select your Apple ID

---

## Step 13 — Build and run

Press **⌘R**.

First build takes 2–3 minutes (compiling GRDB + Metal shaders).
The app opens. It's a three-panel macOS app.

---

## Step 14 — Enter your API key

```
Menu bar → HiggsFieldStudio → Settings   (or ⌘,)
```

Paste your Higgsfield API key in the **API Configuration** field.
Click **Validate & Save**. The app tests the key against the live API.
Once saved: only the last 4 characters are ever shown. The key lives in macOS Keychain.

Get your key at: https://higgsfield.ai → Account → API Keys

---

## Step 15 — Use the app

```
Left sidebar:   Library (Recordings / Uploads / Results / History)
Center:         Live camera preview + recording controls
Right sidebar:  Inference queue + recent results
```

**To record:**
1. Click the camera view in the center
2. Press the red Record button
3. Press Stop — file saves to `~/Movies/Higgsfield Studio/recordings/`

**To run AI inference:**
1. Go to Library → Uploads
2. Drag a video file into the drop zone
3. Click **Send to Higgsfield**
4. Watch the inference queue in the right panel
5. When complete → Results tab shows the AI output

---

# QUICK REFERENCE CARD

| What | Command |
|---|---|
| Run event kiosk | `bash ~/Documents/EverGreen_Amazeum/event_kiosk/run_kiosk.sh` |
| Run training dashboard | `cd ~/Documents/EverGreen_Amazeum/yolo_pipeline && streamlit run app.py` |
| Open macOS app in Xcode | `open ~/Documents/EverGreen_Amazeum/HiggsFieldStudio/Package.swift` |
| Find collected event data | `~/Documents/EverGreen_Amazeum/event_kiosk/event_dataset.db` |
| Find trained models | `~/Documents/EverGreen_Amazeum/yolo_pipeline/projects/runs/` |

---

# THE FULL PIPELINE IN ONE PICTURE

```
AMAZEUM EVENT
     │
     ▼
[event_kiosk] ──── kids throw items ────► event_dataset.db
                                                │
                                                ▼
                                    [yolo_pipeline] Page 1
                                    Upload videos
                                                │
                                                ▼
                                    [yolo_pipeline] Page 2
                                    Draw bounding boxes
                                                │
                                                ▼
                                    [yolo_pipeline] Page 3
                                    Admin review / approve
                                                │
                                                ▼
                                    [yolo_pipeline] Page 4
                                    Build YOLO dataset
                                                │
                                                ▼
                                    [yolo_pipeline] Page 5
                                    Train model → best.pt
                                                │
                                                ▼
                                    [yolo_pipeline] Page 7
                                    Export → CoreML / ONNX
                                                │
                          ┌─────────────────────┘
                          ▼
               [HiggsFieldStudio]
               Record video with camera
               Upload to Higgsfield AI
               View AI-generated results
               Browse history
```
