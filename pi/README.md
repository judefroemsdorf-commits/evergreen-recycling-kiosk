# Running the detector on a Raspberry Pi 5

`detect_pi.py` runs the trash-can detector (`event_kiosk/models/evergreen_trashcan.pt`)
on a Pi 5 with a USB camera such as a Logitech webcam. It was tested on a Mac with a
video file; it has not been run on a Pi yet.

## Setup (once)

Use 64-bit Raspberry Pi OS (Bookworm or newer). In a terminal on the Pi:

```bash
sudo apt update && sudo apt install -y git git-lfs python3-venv v4l-utils
git lfs install
git clone https://github.com/judefroemsdorf-commits/evergreen-recycling-kiosk.git
cd evergreen-recycling-kiosk
python3 -m venv ~/evergreen && source ~/evergreen/bin/activate
pip install ultralytics ncnn
```

The repository is private, so `git clone` asks you to sign in to GitHub. Or copy the
folder over on a USB stick instead; only `pi/` and `event_kiosk/models/evergreen_trashcan.pt`
are needed.

## Run

```bash
source ~/evergreen/bin/activate
python pi/detect_pi.py
```

- The first run converts the model to NCNN (a minute or two), then opens a preview
  window with boxes. Press `q` to quit.
- No screen attached: `python pi/detect_pi.py --no-show` prints what it sees once a second.
- Faster but less accurate: `--imgsz 320`. Most accurate but slower: `--imgsz 640`.
  The default is 416.
- Camera not found: `v4l2-ctl --list-devices` shows the camera numbers; pass one with
  `--source 2`.

## The AI HAT

This script uses the Pi's own processor, not the AI HAT. That is the part that works
today with no extra tooling, and it should give a few frames per second, which is
enough for items lying in a bin.

The AI HAT (a Hailo chip) can run a detector many times faster, but it cannot load a
`.pt` or NCNN file. The model has to be compiled into Hailo's own `.hef` format:

1. Export the model to ONNX (already done: `web_demo/evergreen_trashcan.onnx`).
2. On an x86 Linux computer (not the Pi, not a Mac), install the Hailo Dataflow
   Compiler from the Hailo Developer Zone (free account) and compile the ONNX to
   `.hef`, giving it a few hundred frames from `trash_classifier/dataset_v2` to
   calibrate with. Choose the target that matches your HAT: `hailo8l` for the
   13 TOPS AI HAT+, `hailo8` for the 26 TOPS one.
3. On the Pi, install `hailo-all` and run the `.hef` with Hailo's detection example
   (`hailo-rpi5-examples`), pointing it at the USB camera.

One open question: this detector is a YOLO26 model, and Hailo's tools only compile
the model families they have added support for. If the compiler rejects it, the
fix is to retrain the same dataset on a family Hailo does support (for example
`python train.py --data dataset_v2 --model yolov8s.pt --name trashcan_hailo` in
`trash_classifier/`) and compile that instead.
