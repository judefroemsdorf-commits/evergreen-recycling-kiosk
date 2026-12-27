# Intake classifier (Jude's build book, pages 3 to 8)

One photo in, one word and a percent out: `PET`, `aluminum` or `trash`
(`empty` joins once there are photos of the real intake).

| Step | Script | Build book |
| --- | --- | --- |
| Save 2 photos a second from the clips | `extract_frames.py <clips folder>` | page 4 |
| Sort into folders, hide the TEST set | `build_folders.py` | pages 3 to 5 |
| Split by clip into train and val, train `yolo11n-cls` | `train.py` | page 6 |
| Run the TEST photos, fill in the table, try "not sure" lines | `test.py` | pages 7 and 8 |
| Hold an item up to the camera | `try_camera.py` | page 6, step 4 |

`skip_list.csv` lists the clip photos that are left out (empty tube, blurry, a
hand in the way). `photos/`, `dataset/` and `runs/` are rebuilt by the scripts
and are not in git. The trained model is `weights/evergreen_intake_<date>.pt`.

To add photos: put them in `photos/PET`, `photos/aluminum`, `photos/trash` or
`photos/empty`, named by item like `trash_07_03.jpg` (photos of one item stay
together in train or val), then run `train.py` and `test.py`. Do not run
`build_folders.py` after adding photos by hand: it rebuilds `photos/` from scratch.

## Version 1, 2026-12-27

Trained on 452 PET, 634 aluminum and 41 trash photos (trash copied up to match).
Validation: 95% right, but that is flattering, because clips next to each other
often show the same bottle or can.

TEST (never trained on), 144 photos: **106 right, 74%**. See `results/`.

| It really was | said PET | said aluminum | said trash |
| --- | --- | --- | --- |
| PET (5 clips) | 43 | 33 | 0 |
| aluminum (5 clips) | 1 | 58 | 0 |
| trash (9 cut-outs) | 3 | 1 | 5 |

Why it was wrong: almost every wrong PET photo is one Gatorade bottle (grey
label, orange cap) that it calls aluminum with 90 to 100% confidence. Most PET
training clips are clear bottles, so it learned "colour or a big label means can".
The wrong trash photos are a clear plastic food container it calls PET.

Because those mistakes are confident, no "not sure" line fixes them yet: at 80%,
100 answers are sent right, 31 sent wrong and 13 held back. More photos of
labelled and coloured bottles (new ones, not the TEST ones) are the fix.

Not in this version: the `empty` class, trash photos at the camera spot (the 51
trash photos are cut-outs from the earlier top-down bin videos), and any photo
from the real camera spot 11 in from the item.
