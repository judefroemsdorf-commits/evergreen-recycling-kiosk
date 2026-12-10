"""Live throw watcher for the kiosk camera.

Feed it camera frames as they arrive. It notices a burst of movement (an item
being thrown into the bin), cuts the moving item out of every frame of the
burst by comparing with the still picture from just before it, and — once the
picture settles — asks the throw classifier (trained in trash_classifier/) to
vote over all the cut-outs and name the material.

No Streamlit in here, so it can be tested on a recorded video.
"""
from __future__ import annotations

import threading
import time
from collections import Counter, deque

import cv2
import numpy as np

MIN_CONF = 0.6        # below this average vote the throw is reported as "unsure"
MIN_FRAMES = 3        # throws with fewer usable cut-outs are reported as "unsure"
MIN_THROW_S = 0.3     # shorter bursts of movement are ignored
QUIET_END_S = 0.35    # the throw ends once the picture has been still this long
MAX_THROW_S = 8.0     # safety stop if the picture never settles (camera being moved)
DIFF_GAP_S = 0.15     # movement is measured against the frame from about this long ago
BEFORE_GAP_S = 0.35   # how far back the "before" picture is taken from
MAX_CROPS = 48


def moving_box(frame, before):
    """Box (x1, y1, x2, y2) of the biggest region that differs from `before`, or None."""
    a = cv2.GaussianBlur(cv2.resize(frame, (320, 320)), (5, 5), 0).astype(np.int16)
    b = cv2.GaussianBlur(cv2.resize(before, (320, 320)), (5, 5), 0).astype(np.int16)
    mask = (np.abs(a - b).max(axis=2) > 28).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.dilate(mask, np.ones((15, 15), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, area = stats[i]
    if not 0.01 < area / 320 ** 2 < 0.75:
        return None
    H, W = frame.shape[:2]
    return int(x / 320 * W), int(y / 320 * H), int((x + w) / 320 * W), int((y + h) / 320 * H)


class ThrowTracker:
    """Call update(frame, time_s) for every camera frame; it returns a throw
    dict when one has just finished, otherwise None."""

    def __init__(self, model):
        self.model = model
        self.throws: list[dict] = []      # every finished throw, oldest first
        self.in_throw = False
        self._grays = deque(maxlen=8)     # (time, small grey frame) from the last moments
        self._diffs = deque(maxlen=240)   # recent movement levels, for the "still" baseline
        self._recent = deque(maxlen=12)   # (time, frame) from the last second or so
        self._before = None
        self._crops: list[np.ndarray] = []
        self._start = self._last_active = 0.0

    def tally(self) -> Counter:
        return Counter(t["material"] for t in self.throws)

    def update(self, frame, t: float):
        gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 160)).astype(np.float32)
        finished = None
        older_grays = [g for ts, g in self._grays if ts <= t - DIFF_GAP_S]
        if older_grays:
            d = float(np.abs(gray - older_grays[-1]).mean())
            base = float(np.percentile(self._diffs, 25)) if len(self._diffs) >= 8 else 0.0
            active = d > max(3.0, base * 3)
            if not self.in_throw:
                self._diffs.append(d)
                if active:
                    self.in_throw = True
                    self._start = self._last_active = t
                    self._crops = []
                    older = [f for ts, f in self._recent if ts <= t - BEFORE_GAP_S]
                    self._before = older[-1] if older else (self._recent[0][1] if self._recent else frame)
            if self.in_throw:
                if active:
                    self._last_active = t
                if len(self._crops) < MAX_CROPS:
                    box = moving_box(frame, self._before)
                    if box is not None:
                        x1, y1, x2, y2 = box
                        crop = frame[y1:y2, x1:x2]
                        if min(crop.shape[:2]) >= 40:
                            self._crops.append(crop.copy())
                if t - self._last_active >= QUIET_END_S or t - self._start >= MAX_THROW_S:
                    finished = self._finish()
        if not self.in_throw:
            self._recent.append((t, frame.copy()))
        self._grays.append((t, gray))
        return finished

    def _finish(self):
        self.in_throw = False
        start, end, crops = self._start, self._last_active, self._crops
        self._crops, self._before = [], None
        self._recent.clear()
        if end - start < MIN_THROW_S and len(crops) < MIN_FRAMES:
            return None
        if not crops:
            return None   # movement with nothing to cut out (lighting change, camera bump)
        res = self.model.predict(crops, imgsz=224, verbose=False)
        mean = np.mean([r.probs.data.cpu().numpy() for r in res], axis=0)
        names = res[0].names
        material = "unsure"
        if len(crops) >= MIN_FRAMES and mean.max() >= MIN_CONF:
            material = names[int(mean.argmax())]
        throw = {"start_s": round(start, 2), "end_s": round(end, 2), "material": material,
                 "confidence": round(float(mean.max()), 3), "frames": len(crops),
                 "scores": {names[k]: round(float(v), 3) for k, v in enumerate(mean)}}
        self.throws.append(throw)
        return throw


class ThrowWatcher(threading.Thread):
    """Reads the camera steadily in the background (the preview only redraws a
    few times a second, which is too slow to catch an item in flight), keeps the
    newest frame for the preview, and feeds the tracker about 10 frames a second.
    Stops by itself if nobody has asked for a frame for a few seconds."""

    FEED_EVERY_S = 0.1
    IDLE_STOP_S = 5.0

    def __init__(self, cap, tracker: ThrowTracker, transform=None):
        super().__init__(daemon=True)
        self.cap, self.tracker = cap, tracker
        self.transform = transform   # optional frame -> frame (camera-angle correction)
        self.failed = False
        self._latest = None
        self._lock = threading.Lock()
        self._stop_flag = threading.Event()
        self._last_asked = time.monotonic()

    def latest(self):
        """Newest camera frame (or None if none has arrived yet)."""
        self._last_asked = time.monotonic()
        with self._lock:
            return None if self._latest is None else self._latest.copy()

    def stop(self) -> None:
        self._stop_flag.set()
        if self.is_alive() and threading.current_thread() is not self:
            self.join(timeout=2.0)

    def run(self) -> None:
        last_feed = 0.0
        while not self._stop_flag.is_set():
            if time.monotonic() - self._last_asked > self.IDLE_STOP_S:
                return
            try:
                ok, frame = self.cap.read()
            except Exception:
                ok, frame = False, None
            if not ok or frame is None:
                self.failed = True
                return
            if self.transform is not None:
                try:
                    frame = self.transform(frame)
                except Exception:
                    pass
            with self._lock:
                self._latest = frame
            now = time.monotonic()
            if now - last_feed >= self.FEED_EVERY_S:
                last_feed = now
                try:
                    self.tracker.update(frame, now)
                except Exception:
                    pass  # a model hiccup must never stop the camera
