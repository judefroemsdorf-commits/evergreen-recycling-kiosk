"""Build book pages 3 to 5: sort the photos into folders and hide the TEST set.

Makes photos/PET, photos/aluminum, photos/trash, photos/empty and photos/TEST.

  - Clip photos come from frames_all/ (made by extract_frames.py), minus the
    ones listed in skip_list.csv (empty tube, blurry, a hand in the way).
  - Clips in RELABEL were filed under the wrong material and are moved.
  - 5 PET clips and 5 aluminum clips go to TEST and are never trained on.
  - The earlier bin videos add close-up cut-outs of bottles, cans and "other"
    items (trash_classifier/dataset_crops). Those are the only trash photos so
    far; the cut-outs from two whole videos are kept for TEST.
  - empty stays empty until photos of the real intake are taken.

Usage: ../.venv/bin/python build_folders.py
"""
import csv
import shutil
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CROPS = ROOT.parent / "trash_classifier" / "dataset_crops"

RELABEL = {"aluminum_0049": "PET"}                    # a Dasani bottle filed with the cans
TEST_CLIPS = {"pet_0143", "pet_0144", "pet_0145", "pet_0146", "pet_0147",
              "aluminum_0129", "aluminum_0130", "aluminum_0132", "aluminum_0133", "aluminum_0134"}
TEST_BIN_VIDEOS = {"IMG_0372", "IMG_0378"}            # the bin videos the earlier models never trained on
CROP_CLASS = {"PET Plastic": "PET", "Aluminum": "aluminum", "Other": "trash"}


def main():
    out = ROOT / "photos"
    shutil.rmtree(out, ignore_errors=True)
    for name in ("PET", "aluminum", "trash", "empty", "TEST/PET", "TEST/aluminum", "TEST/trash"):
        (out / name).mkdir(parents=True)
    skip = {r["file"] for r in csv.DictReader(open(ROOT / "skip_list.csv"))}
    n = Counter()
    for r in csv.DictReader(open(ROOT / "frames_all" / "frames.csv")):
        if r["file"] in skip:
            continue
        material = RELABEL.get(r["clip"], r["material"])
        name = r["file"] if material == r["material"] else f"{material.lower()}_was_{r['file']}"
        folder = f"TEST/{material}" if r["clip"] in TEST_CLIPS else material
        shutil.copy(ROOT / "frames_all" / r["material"] / r["file"], out / folder / name)
        n[folder] += 1
    for crop in sorted(CROPS.glob("*/*/*.jpg")):
        material = CROP_CLASS[crop.parent.name]
        video = crop.name[:8]
        if video in TEST_BIN_VIDEOS:
            if material != "trash":
                continue                               # PET and aluminum are tested on clips
            folder = "TEST/trash"
        else:
            folder = material
        shutil.copy(crop, out / folder / f"bin_{crop.name}")
        n[folder] += 1
    (out / "empty" / "READ_ME.txt").write_text(
        "Nothing here yet. Take about 150 photos of the empty intake at the camera spot\n"
        "(build book page 4), put them in this folder, then run train.py again.\n")
    for folder in sorted(n):
        print(f"{folder:16s} {n[folder]}")


if __name__ == "__main__":
    main()
