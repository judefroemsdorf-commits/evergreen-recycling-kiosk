# EverGreen Amazeum

Four folders. Two commands to run anything.

---

## Folder Map

```
EverGreen_Amazeum/
│
├── event_kiosk/          ← RUN THIS AT THE AMAZEUM EVENT
│   ├── event_kiosk.py    ← the kiosk app (6 screens: capture → analyze → label → dashboard)
│   └── run_kiosk.sh      ← one-click launcher
│
├── yolo_pipeline/        ← RUN THIS TO TRAIN THE AI MODEL
│   ├── app.py            ← admin dashboard (7 pages: annotate, review, build dataset, train, export)
│   ├── requirements.txt
│   ├── evergreen/        ← core modules (edge detection, annotation, training, etc.)
│   │   └── pages/        ← 7 Streamlit pages
│   └── projects/         ← your datasets and trained model weights live here
│
├── HiggsFieldStudio/     ← THE MACOS APP (open in Xcode)
│   ├── Package.swift     ← open this file in Xcode to build
│   ├── HiggsFieldStudio/ ← 102 Swift source files
│   ├── HiggsFieldStudioTests/
│   └── HiggsFieldStudioUITests/
│
└── docs/                 ← architecture and design documents
    ├── higgsfield_studio_architecture.docx
    ├── higgsfield_studio_execution_spec.docx
    ├── higgsfield_studio_spec_part1_*.docx
    ├── higgsfield_studio_spec_part2_*.docx
    ├── higgsfield_studio_spec_part3_*.docx
    └── EverGreen_original_source/  ← original source backup
```

---

## How to Run

### At the Amazeum event (event kiosk)
```bash
bash ~/Documents/EverGreen_Amazeum/event_kiosk/run_kiosk.sh
```
Opens at http://localhost:8501 — full screen the browser window.

### YOLO training dashboard (admin use)
```bash
cd ~/Documents/EverGreen_Amazeum/yolo_pipeline
pip install -r requirements.txt --break-system-packages
streamlit run app.py
```
Opens at http://localhost:8501

### HiggsField Studio macOS app (Xcode)
```bash
open ~/Documents/EverGreen_Amazeum/HiggsFieldStudio/Package.swift
```
Then press ⌘R in Xcode to build and run.

---

## Order of Operations (event day)

1. **Event kiosk** — kids throw items, data gets collected into `event_kiosk/event_dataset.db`
2. **YOLO pipeline** — import that data, annotate, build dataset, train model
3. **HiggsField Studio** — use the trained model + Higgsfield AI for video inference
