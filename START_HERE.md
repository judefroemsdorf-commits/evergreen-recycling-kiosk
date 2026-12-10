# EverGreen App — Start Here

> This is the original workstation guide. For this GitHub handoff, use [README.md](README.md), [docs/HANDOFF.md](docs/HANDOFF.md), and the root setup/launch scripts. The paths and dependency commands below describe the previous workstation.

Everything for the EverGreen kiosk and its AI lives in this folder.

---

## Folder map

```
~/Documents/EverGreen App/
│
├── START_HERE.md          ← this file
│
├── event_kiosk/           ★ THE APP — run this at the event
│   ├── run_kiosk.sh           one-click launcher (use this)
│   ├── event_kiosk.py         the app itself
│   ├── models/                ★ YOUR TRAINED MODELS
│   │   ├── evergrraw.pt         raw-frame model   (YOLO26s-seg, 22 MB)
│   │   └── evergredge.pt        edge-frame model  (YOLO26s-seg, 22 MB)
│   ├── event_frames/          ★ YOUR TRAINING DATA — 40 throws, 8,124 images (2.3 GB)
│   ├── event_frames_live_test/  live AI test results (one folder per test throw)
│   ├── event_dataset.db       ★ THE DATABASE — 46 labeled entries + live AI results
│   └── camera_selection.json  remembers which camera you picked
│
├── yolo_pipeline/         training dashboard — annotate, build datasets, train new models
│   ├── app.py
│   └── projects/              datasets + trained weights land here
│
└── docs/                  specs and older guides
    ├── OLD_README.md          superseded by this file
    ├── OLD_SETUP_AND_RUN.md   superseded by this file
    └── EverGreen_original_source/
```

**Not in this folder:** HiggsField Studio (the Xcode/Swift app) stayed at
`~/Documents/EverGreen_Amazeum/HiggsFieldStudio/`, and the landing-page website
is still at `~/Downloads/Code/EverGreen/evergreen-landing/`.

---

## Run the kiosk (this is the one you want at the event)

Open Terminal and paste:

```bash
cd ~/Documents/"EverGreen App"/event_kiosk && ./run_kiosk.sh
```

Then open your browser to: **http://localhost:8501**

That script installs/updates dependencies automatically, then starts the kiosk.
First launch takes ~30 seconds; after that it's a few seconds.

**To stop it:** press `Ctrl + C` in that Terminal window.

> ⚠️ **Always launch with `run_kiosk.sh`, not `streamlit run` directly.**
> The script wraps the app in a relaunch loop that the in-app
> "Restart camera system" button depends on. Without it, that button just quits.

---

## Using the kiosk

At the top of the first screen you pick one of two modes:

### 🎓 Training Mode — collect data (the default)
Kid throws an item → 4-second capture → the app scores every frame for sharpness
→ kid types the brand → saved to your dataset.
Lands in `event_frames/#N Entry Amazeum Training EverGreen/` and the `items` table.

### 🧠 Live AI Test Mode — show the AI working
Kid throws an item → 4-second capture → **both models** run on 8 key frames →
you see each model's read per frame (✅ Agree / ⚠️ Disagree) → one combined verdict
like "🥫 ALUMINUM — 94% confident". Then tap ✅ right / ❌ wrong / Skip to log accuracy.
Nothing here touches your training dataset.
Lands in `event_frames_live_test/` and the `live_inference_*` tables.

Live AI Test Mode uses a **separate entry counter** from Training Mode — the two
numbering sequences never mix.

---

## Choosing a camera

The kiosk lists only cameras that actually exist, by real name:

```
💻 MacBook Air Camera        — Built-in Camera
🔌 onn 4K Webcam             — USB Camera
📱 Rahul's iPhone 16 Camera  — Continuity Camera
```

It defaults to **USB first, then built-in**. Your iPhone is *never* auto-picked
unless it's the only camera available. Your choice is remembered across restarts.

### If you plug in a camera and it doesn't appear

Press **"🔄 Refresh camera list"**. If the camera still isn't listed, the app will
tell you by name and show a **"🔁 Restart camera system"** button — tap it.

This is a macOS limitation, not a bug: macOS only shows a program the cameras that
existed *when that program started*. A restart is the only real fix, so the app
does it for you in ~5 seconds and reconnects on its own. Your camera choice survives.

### If macOS blocks the camera

You'll see a message pointing to **System Settings → Privacy & Security → Camera**.
Allow Terminal there, then relaunch the kiosk.

---

## Train new models (optional — not needed for the event)

The kiosk and the pipeline both default to port 8501, so give the pipeline a
different port to run them side by side:

```bash
cd ~/Documents/"EverGreen App"/yolo_pipeline && streamlit run app.py --server.port 8502
```

Then open: **http://localhost:8502**

> Don't run `pip install -r requirements.txt` here unless you need to — it pins
> `ultralytics>=8.3.0`, and your models **require 8.4.0+** (8.3.x cannot load them
> at all). Your system already has 8.4.84 installed, which satisfies everything.

---

## Getting your data out

Both modes have download buttons in the app:

- **Download #N Entry …** — zips that one throw (frames, video, labels, info)
- **Download ALL N Sessions** — zips the entire training dataset

Or just copy the folders directly out of `event_kiosk/event_frames/`.

---

## Before the event — 5-minute check

```bash
cd ~/Documents/"EverGreen App"/event_kiosk && ./run_kiosk.sh
```

1. [ ] Kiosk opens at http://localhost:8501
2. [ ] Your camera is listed by name and preview is smooth (no flicker)
3. [ ] One real throw in **Training Mode** → label it → it saves
4. [ ] One real throw in **Live AI Test Mode** → verdict appears → tap ✅/❌
5. [ ] Unplug/replug a camera → Refresh → Restart button → camera appears

---

## Facts worth knowing

- **Both models are segmentation models** (YOLO26s-seg) trained on two different
  datasets — one on raw frames, one on Canny-edge frames. They return masks and
  boxes, and classify into `Aluminum` or `PET Plastic`.
- **Requires `ultralytics >= 8.4.0`.** Version 8.3.x throws
  `AttributeError: Can't get attribute 'Segment26'` and cannot load these models.
  `run_kiosk.sh` handles this for you.
- **The edge model only ever sees frames from the app's own edge function**
  (Canny 40/120 after a 5×5 blur). Feeding it differently-processed frames would
  quietly wreck its accuracy with no error — so don't change that function.
- **The database is one file:** `event_kiosk/event_dataset.db`. Back it up by
  copying that single file.
- Live-test entry **#1** exists in the database with reconstructed metadata but no
  images (its files were lost on 2026-07-03). Delete it if you want a clean event log.
