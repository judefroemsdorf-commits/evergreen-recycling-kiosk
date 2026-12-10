"""Find each throw in a video and name its material from how the item looks in flight.

A "throw" is a burst of movement in the picture. Every frame of the burst is
compared with the still picture just before it, the part that changed is cut
out, and the motion classifier votes over all of those cut-outs together
(one decision per whole throw, which is where it was most accurate).
"""
from pathlib import Path

import cv2
import numpy as np

from build_motion_dataset import throw_crops

ROOT = Path(__file__).resolve().parent
MOTION_WEIGHTS = ROOT / "runs/motion/weights/best.pt"
MIN_CONF = 0.6   # below this average vote the throw is reported as "unsure"
MIN_FRAMES = 3   # throws with fewer usable cut-outs are reported as "unsure"


def find_throws(video):
    """Return [(start_s, end_s), ...] for every burst of movement in the video."""
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(fps / 6))
    prev, d, i = None, [], 0
    while cap.grab():
        if i % step == 0:
            ok, fr = cap.retrieve()
            if not ok:
                break
            g = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), (160, 160)).astype(np.float32)
            if prev is not None:
                d.append(float(np.abs(g - prev).mean()))
            prev = g
        i += 1
    cap.release()
    if not d:
        return []
    d = np.array(d)
    dt = step / fps
    active = d > max(3.0, np.percentile(d, 25) * 3)
    throws, i = [], 0
    while i < len(active):
        if not active[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(active) and active[j + 1:j + 4].any():  # bridge gaps up to 2 samples
            j += 1
        if (j - i + 1) * dt >= 0.3:
            throws.append((round(i * dt, 1), round((j + 1) * dt, 1)))
        i = j + 1
    return throws


def classify_throws(video, model, throws=None):
    """Return one dict per throw: start_s, end_s, material, conf, frames, scores."""
    if throws is None:
        throws = find_throws(video)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out = []
    for start, end in throws:
        crops = [c for _, c in throw_crops(cap, fps, start, end)]
        entry = {"start_s": start, "end_s": end, "material": "unsure", "conf": 0.0,
                 "frames": len(crops), "scores": {}}
        if crops:
            res = model.predict(crops, imgsz=224, verbose=False)
            mean = np.mean([r.probs.data.cpu().numpy() for r in res], axis=0)
            names = res[0].names
            entry["scores"] = {names[k]: round(float(v), 3) for k, v in enumerate(mean)}
            entry["conf"] = round(float(mean.max()), 3)
            if len(crops) >= MIN_FRAMES and mean.max() >= MIN_CONF:
                entry["material"] = names[int(mean.argmax())]
        out.append(entry)
    cap.release()
    return out
