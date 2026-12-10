"""Exercise portability, review decisions, imports, dataset isolation, and UI startup."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
TEMP = tempfile.TemporaryDirectory(prefix="evergreen-tests-")
os.environ["EVERGREEN_PROJECT_DIR"] = str(Path(TEMP.name) / "training")
os.environ["EVERGREEN_KIOSK_DATA_DIR"] = str(Path(TEMP.name) / "kiosk")
sys.path.insert(0, str(ROOT / "yolo_pipeline"))
sys.path.insert(0, str(ROOT / "event_kiosk"))

import cv2
import numpy as np
from evergreen.constants import PROJECT_DIR
from evergreen import database as db
from evergreen.kiosk_importer import import_kiosk_sessions
from evergreen.annotation_utils import save_annotation_full
from evergreen.dataset_builder import build_yolo_datasets, _split_sample_ids
import event_kiosk as kiosk


class HandoffTests(unittest.TestCase):
    def setUp(self):
        shutil.rmtree(PROJECT_DIR, ignore_errors=True)
        shutil.rmtree(kiosk.DATA_DIR, ignore_errors=True)
        db.init_db()
        kiosk.DATA_DIR.mkdir(parents=True)

    def captures(self, count=3):
        source = Path(TEMP.name) / "captures"
        shutil.rmtree(source, ignore_errors=True)
        for i in range(count):
            folder = source / f"entry_{i}"
            (folder / "raw").mkdir(parents=True)
            (folder / "info.json").write_text(json.dumps({"session_id": f"s{i}", "brand": "Test", "item_type": "PET Bottle"}))
            for n in range(3):
                cv2.imwrite(str(folder / "raw" / f"frame_{n:04}.jpg"), np.full((64,64,3), i*50, dtype=np.uint8))
        return source

    def test_edge_preprocessing_matches_training_contract(self):
        frame = np.zeros((100,100,3), dtype=np.uint8)
        frame[25:75,25:75] = 255
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mask = cv2.Canny(cv2.GaussianBlur(gray,(5,5),0),40,120)
        expected = frame.copy()
        expected[mask > 0] = [0,230,80]
        np.testing.assert_array_equal(kiosk.edge_overlay(frame),expected)
        self.assertTrue(np.any(mask))

    def test_can_summary_lists_kinds_seen_in_enough_frames(self):
        det = lambda kind, conf=.9: {"kind": kind, "confidence": conf}
        frames = [[det("PET Plastic"), det("PET Plastic"), det("Aluminum", .8)]] * 6 + [[det("Other", .5)], []]
        summary = kiosk.summarize_can(frames)
        self.assertEqual(summary["PET Plastic"], {"present": True, "frames": 6, "count": 2, "confidence": .9})
        self.assertTrue(summary["Aluminum"]["present"])
        self.assertFalse(summary["Other"]["present"])  # 1 of 8 keyframes is below the 25% share
        self.assertEqual(kiosk.can_label(summary), "PET Plastic + Aluminum")

    def test_empty_can_is_not_flagged_for_review(self):
        self.assertIsNone(kiosk.can_label(kiosk.summarize_can([[], [], []])))
        self.assertEqual(kiosk.compute_review_flag([[], [], []]), (0.0, 0.0, False, None))
        self.assertEqual(kiosk.compute_review_flag([]), (0.0, 0.0, False, None))

    def test_review_flags_unsure_or_inconsistent_scans(self):
        det = lambda conf: {"kind": "Aluminum", "confidence": conf}
        conf, rate, review, reason = kiosk.compute_review_flag([[det(.9)]] + [[]] * 7)
        self.assertEqual((conf, rate, review, reason), (.9, .125, True, "low_detection_rate"))
        self.assertEqual(kiosk.compute_review_flag([[det(.4)]] * 4)[2:], (True, "low_confidence"))
        self.assertEqual(kiosk.compute_review_flag([[det(.9)]] * 4)[2:], (False, None))

    def test_detector_runs_on_a_blank_frame(self):
        if not kiosk.TRASH_MODEL_PATH.exists():
            self.skipTest("model weights not present")
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        per_frame, rows = kiosk.run_trash_inference([frame], [0], 7)
        self.assertEqual(per_frame[0]["annot"].shape, frame.shape)
        self.assertGreaterEqual(len(rows), 1)
        self.assertEqual(rows[0]["model"], "trashcan")

    def test_throw_tracker_reports_a_throw_after_movement_stops(self):
        from throw_tracker import ThrowTracker
        tracker = ThrowTracker(kiosk.YOLO(str(kiosk.THROW_MODEL_PATH)))
        still = np.full((480, 480, 3), 200, np.uint8)
        t = 0.0
        for _ in range(10):                      # a still bin
            self.assertIsNone(tracker.update(still, t)); t += 0.1
        for i in range(8):                       # an item moving through it
            frame = still.copy()
            cv2.rectangle(frame, (60 + 30 * i, 60 + 30 * i), (220 + 30 * i, 220 + 30 * i), (20, 60, 160), -1)
            tracker.update(frame, t); t += 0.1
        self.assertTrue(tracker.in_throw)
        for _ in range(10):                      # still again
            tracker.update(still, t); t += 0.1
        self.assertFalse(tracker.in_throw)
        self.assertEqual(len(tracker.throws), 1)
        self.assertIn(tracker.throws[0]["material"], (*kiosk.TRASH_KINDS, "unsure"))
        self.assertEqual(sum(tracker.tally().values()), 1)

    def test_camera_angle_correction_straightens_the_marked_floor(self):
        from view_correction import correct_view, valid_corners
        corners = [[0.30, 0.20], [0.70, 0.25], [0.85, 0.80], [0.15, 0.75]]   # a lopsided floor
        frame = np.zeros((400, 600, 3), np.uint8)
        pts = (np.array(corners) * [600, 400]).astype(np.int32)
        cv2.fillPoly(frame, [pts], (255, 255, 255))
        self.assertTrue(valid_corners(corners))
        self.assertFalse(valid_corners([[0, 0], [1, 1], [1, 0], [0, 1]]))            # crossed over
        self.assertIs(correct_view(frame, {"enabled": False, "corners": corners}), frame)
        fixed = correct_view(frame, {"enabled": True, "corners": corners})
        self.assertEqual(fixed.shape, frame.shape)
        white = cv2.findNonZero(cv2.cvtColor(fixed, cv2.COLOR_BGR2GRAY))
        x, y, w, h = cv2.boundingRect(white)
        filled = len(white) / (w * h)
        self.assertGreater(filled, 0.97)   # the floor is now a rectangle, not a slanted shape

    def test_import_preserves_human_review_on_repeat(self):
        source = self.captures(1)
        first = import_kiosk_sessions(source,3)
        self.assertEqual(first["frames_added"],3)
        self.assertEqual(db.list_samples()[0]["status"],"admin_review_pending")
        fr = db.get_frames("kiosk_s0")[0]
        db.update_frame(fr["frame_id"],is_selected=1,is_rejected=0)
        db.update_sample_status("kiosk_s0","admin_approved")
        again = import_kiosk_sessions(source,3)
        self.assertEqual(again["frames_added"],0)
        self.assertEqual(len(db.list_samples()),1)
        self.assertEqual(db.get_sample("kiosk_s0")["status"],"admin_approved")
        self.assertEqual(db.get_frame(fr["frame_id"])["is_selected"],1)
        self.assertEqual(db.list_annotations(),[])

    def test_dataset_preserves_video_groups_and_label_shapes(self):
        source = self.captures()
        import_kiosk_sessions(source,3)
        for sample in db.list_samples():
            for fr in db.get_frames(sample["sample_id"]):
                save_annotation_full(sample["sample_id"],fr["frame_id"],"PET_bottle",(.5,.5,.3,.6),[],frame_path=fr["file_path"])
        result = build_yolo_datasets()
        self.assertNotIn("error",result)
        sets = [set(result[key]) for key in ["train_ids","val_ids","test_ids"]]
        self.assertTrue(all(sets))
        self.assertFalse(sets[0]&sets[1] or sets[1]&sets[2] or sets[0]&sets[2])
        root = Path(result["root"])
        for task,fields in [("detection",5),("pose",35)]:
            for split in ["train","val","test"]:
                labels = list((root/task/"labels"/split).glob("*.txt"))
                self.assertEqual(len(labels),3)
                self.assertEqual(len(labels[0].read_text().split()),fields)

    def test_small_video_groups_never_overlap(self):
        self.assertEqual(_split_sample_ids(["a"]),{"a":"train"})
        splits = _split_sample_ids(["a","a","b"])
        self.assertEqual(len(splits),2)
        self.assertEqual(set(splits.values()),{"train","test"})

    def test_paths_do_not_depend_on_launch_directory(self):
        env = dict(os.environ)
        env.pop("EVERGREEN_PROJECT_DIR",None)
        env.pop("EVERGREEN_KIOSK_DATA_DIR",None)
        code = (f"import sys;sys.path[:0]=[{str(ROOT/'event_kiosk')!r},{str(ROOT/'yolo_pipeline')!r}];"
                "import event_kiosk;from evergreen.constants import PROJECT_DIR;"
                f"assert event_kiosk.DATASET_DB == __import__('pathlib').Path({str(ROOT/'event_kiosk/event_dataset.db')!r});"
                f"assert PROJECT_DIR == __import__('pathlib').Path({str(ROOT/'yolo_pipeline/projects/evergreen_v1')!r})")
        result = subprocess.run([sys.executable,"-c",code],cwd=TEMP.name,env=env,capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)

    def test_kiosk_mode_gate_renders(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file(str(ROOT/"event_kiosk/event_kiosk.py"),default_timeout=30).run()
        self.assertEqual(len(app.exception),0,str(app.exception))
        self.assertGreater(len(app.button),0)

    def test_all_pipeline_pages_render(self):
        from streamlit.testing.v1 import AppTest
        sys.path.insert(0,str(ROOT/"yolo_pipeline"))
        app = AppTest.from_file(str(ROOT/"yolo_pipeline/app.py"),default_timeout=30).run()
        self.assertEqual(len(app.exception),0,str(app.exception))
        options = app.sidebar.radio[0].options
        self.assertEqual(len(options),7)
        for option in options:
            app.sidebar.radio[0].set_value(option).run()
            self.assertEqual(len(app.exception),0,f"{option}: {app.exception}")


if __name__ == "__main__":
    unittest.main()
