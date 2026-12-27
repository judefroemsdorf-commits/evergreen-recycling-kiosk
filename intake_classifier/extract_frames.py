"""Build book page 4, step 1: save about 2 photos from each second of the clips.

Reads the PET and aluminum clips and writes photos named by clip, like
pet_0050_03.jpg, into frames_all/<material>/. Dark photos are skipped here;
blurry and empty-tube photos are sorted out afterwards by sort_frames.py.

Usage: ../.venv/bin/python extract_frames.py "/path/to/EverGreen_AI_Training_Clips"
"""
import csv
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent
PER_SECOND = 2
TOO_DARK = 40          # average brightness out of 255


def main(clips_dir):
    clips_dir = Path(clips_dir)
    out = ROOT / "frames_all"
    rows = []
    for folder, name in (("pet", "PET"), ("aluminum", "aluminum")):
        (out / name).mkdir(parents=True, exist_ok=True)
        for clip in sorted((clips_dir / folder).glob("*.mp4")):
            video = cv2.VideoCapture(str(clip))
            step = max(1, round((video.get(cv2.CAP_PROP_FPS) or 30) / PER_SECOND))
            i = saved = 0
            while True:
                ok, frame = video.read()
                if not ok:
                    break
                if i % step == step // 2:
                    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    if grey.mean() >= TOO_DARK:
                        file = f"{folder}_{clip.stem}_{saved:02d}.jpg"
                        cv2.imwrite(str(out / name / file), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                        sharp = cv2.Laplacian(cv2.resize(grey, (640, 360)), cv2.CV_64F).var()
                        rows.append([name, f"{folder}_{clip.stem}", file, round(float(grey.mean()), 1), round(float(sharp), 1)])
                        saved += 1
                i += 1
    with open(ROOT / "frames_all" / "frames.csv", "w", newline="") as f:
        csv.writer(f).writerows([["material", "clip", "file", "brightness", "sharpness"], *rows])
    print(len(rows), "photos saved from", len({r[1] for r in rows}), "clips")


if __name__ == "__main__":
    main(sys.argv[1])
