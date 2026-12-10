# Handoff validation

Validated locally on October 20, 2026, on macOS Apple Silicon with Python 3.11.15 in a newly created virtual environment.

- Clean dependency install: passed. `pip check` reported no broken requirements.
- Ten regression tests: passed. Coverage includes exact edge preprocessing, ensemble/review decisions, repeat imports preserving human decisions, detection/pose label construction, video-level split isolation, launch-directory independence, kiosk mode gate, and all seven training pages.
- Full asset check: 8,990 immutable asset hashes matched. Both working database snapshots passed SQLite integrity checks. The manifest also records the original hashes of the two writable databases.
- Model smoke test: both supplied segmentation weights loaded and ran on an included frame. The ensemble returned `PET Plastic`; this checks execution, not accuracy against a held-out label.
- Recorded-video smoke test: eight keyframes produced sixteen raw/edge reads. That capture produced no detections at the configured 0.25 threshold and was flagged for low confidence and low detection rate. This result is not evidence of acceptable field accuracy.
- Capture import: all 42 available training sessions registered, with 504 sampled frames and no generated annotations.
- Launcher health: both kiosk and training dashboard started from an unrelated working directory and returned `ok` from their Streamlit health endpoints.
- Shell syntax and Python compilation: passed.

The repository's GitHub Actions workflow repeats the regression tests on Linux CPU and runs both model weights on a blank image. The current run is visible in the repository's Actions tab.

The receiving site's camera, live throw timing, lighting, segmentation quality, sorter integration, and held-out accuracy require acceptance with its hardware. Original human segmentation masks and training-run configuration for the supplied weight pair were not present in the source folder.
