"""Post-classification: turn raw detections into a better material call.

Three sources of evidence are blended for every boxed item:
  1. the detector's own guess (PET Plastic / Aluminum / Other),
  2. tell-tale features found on the item: a PET wrap label or a bottle
     cap/neck votes "PET Plastic", a can end (pull tab / domed base) votes "Aluminum",
  3. optionally a close-up classifier that looks at the cut-out item alone.
Across several frames (3-10) of the same scene, the same item is linked by
position and its material is decided by the summed evidence of all frames.
"""
import numpy as np

ITEMS = ["PET Plastic", "Aluminum", "Other"]
FEATURE_VOTE = {"PET label": 0, "Bottle cap": 0, "Can end": 1}  # feature -> item index it supports
W_FEATURE = 0.5   # weight of one feature's confidence
W_CROP = 0.6      # weight of the close-up classifier
FEAT_CONF = 0.30  # features below this are ignored


def raw_detect(model, image, conf=0.2, imgsz=640):
    """Run the detector once. Returns (items, feats); boxes are x1,y1,x2,y2 pixels."""
    r = model.predict(image, conf=min(conf, FEAT_CONF), imgsz=imgsz, verbose=False)[0]
    items, feats = [], []
    for b in r.boxes:
        name = r.names[int(b.cls)]
        d = {"name": name, "conf": float(b.conf), "box": [float(v) for v in b.xyxy[0]]}
        (items if name in ITEMS else feats).append(d)
    return items, feats


def _area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _inter(a, b):
    return _area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])


def iou(a, b):
    i = _inter(a, b)
    return i / (_area(a) + _area(b) - i + 1e-9)


def fuse(items, feats, image=None, crop_model=None, use_features=True):
    """Give every item a score per material and pick the best. Returns new item dicts."""
    out = []
    scores = []
    for it in items:
        s = np.zeros(3)
        s[ITEMS.index(it["name"])] = it["conf"]
        scores.append(s)
    if use_features and items:
        for f in feats:
            if f["conf"] < FEAT_CONF:
                continue
            # a feature belongs to the smallest item box that mostly contains it
            owners = [i for i, it in enumerate(items) if _inter(f["box"], it["box"]) >= 0.7 * _area(f["box"])]
            if not owners:
                continue
            i = min(owners, key=lambda k: _area(items[k]["box"]))
            scores[i][FEATURE_VOTE[f["name"]]] += W_FEATURE * f["conf"]
            items[i].setdefault("features", []).append(f["name"])
    if crop_model is not None and image is not None and items:
        H, W = image.shape[:2]
        crops = []
        for it in items:
            x1, y1, x2, y2 = it["box"]
            px, py = (x2 - x1) * 0.12, (y2 - y1) * 0.12
            crops.append(image[int(max(y1 - py, 0)):int(min(y2 + py, H)), int(max(x1 - px, 0)):int(min(x2 + px, W))])
        for i, r in enumerate(crop_model.predict(crops, imgsz=224, verbose=False)):
            p = r.probs.data.cpu().numpy()
            for j, n in r.names.items():
                scores[i][ITEMS.index(n)] += W_CROP * float(p[j])
    for it, s in zip(items, scores):
        k = int(s.argmax())
        out.append({"name": ITEMS[k], "conf": float(min(1.0, s[k] / max(s.sum(), 1e-9) * max(it["conf"], s[k] / (1 + W_CROP)))),
                    "det_conf": it["conf"], "box": it["box"], "scores": s.tolist(),
                    "features": it.get("features", [])})
    return out


def vote_across_frames(frames_items, min_iou=0.4, min_share=0.4):
    """Link the same item across a group of frames and let the frames vote.

    frames_items: list (one entry per frame) of fused item lists.
    Returns one list of items for the group: each has the material with the most
    summed evidence, and is kept only if seen in at least `min_share` of frames.
    """
    tracks = []
    for items in frames_items:
        taken = set()
        for it in sorted(items, key=lambda d: -d["det_conf"]):
            best, bi = min_iou, None
            for ti, t in enumerate(tracks):
                if ti in taken:
                    continue
                v = iou(it["box"], t["box"])
                if v > best:
                    best, bi = v, ti
            if bi is None:
                tracks.append({"box": it["box"], "scores": np.array(it["scores"]), "n": 1,
                               "conf": [it["det_conf"]], "features": set(it["features"])})
                taken.add(len(tracks) - 1)
            else:
                t = tracks[bi]
                t["box"] = it["box"]
                t["scores"] += np.array(it["scores"])
                t["n"] += 1
                t["conf"].append(it["det_conf"])
                t["features"] |= set(it["features"])
                taken.add(bi)
    need = max(1, int(np.ceil(min_share * len(frames_items))))
    out = []
    for t in tracks:
        if t["n"] < need:
            continue
        k = int(t["scores"].argmax())
        out.append({"name": ITEMS[k], "conf": float(np.mean(t["conf"])), "det_conf": float(np.mean(t["conf"])),
                    "box": t["box"], "scores": (t["scores"] / t["n"]).tolist(), "frames": t["n"],
                    "features": sorted(t["features"])})
    return out
