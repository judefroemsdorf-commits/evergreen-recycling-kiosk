# Project lead handoff

## Source and scope

The selected source is `EverGreen App copy`. Its kiosk source was modified on July 27, 2026, after the main `EverGreen App` kiosk source. It includes the newer visitor interface plus the shared Public/Developer dual-model inference and human review flow. The two model files, event database, and training dashboard match the main folder.

Every substantive file from that selected copy is represented in `data/source-provenance.json`. `data/asset-manifest.json` records the SHA-256 and byte size of each shipped binary asset. Original specifications and older guides remain under `docs/`; use the repository README for the current setup commands. The old guides refer to the previous author's local folders.

The separate HiggsFieldStudio Swift/Xcode app and landing-page website were outside the selected kiosk/pipeline folder. Their specifications are retained here; their separate source trees are not part of this handoff.

## Changes for this handoff

- Launchers use the repository's virtual environment and separate ports (8501 and 8502).
- Dependencies are pinned; macOS camera dependencies install only on macOS. The kiosk and training dashboard use the same OpenCV package.
- Kiosk and pipeline data paths resolve relative to the source directory, with environment overrides for separate runtime workspaces.
- The capture importer registers recorded training throws for review without inventing boxes, keypoints, masks, or approvals.
- The headless prediction command uses the kiosk's own preprocessing, model calls, ensemble, and review thresholds.
- Integrity checks cover the original assets, databases, and optional model inference. Regression tests and GitHub Actions cover the handoff workflow.

## Data state

`data/source-state.json` is the exact machine-readable inventory. The selected copy contains 47 training database rows, 8 live-test sessions, and 128 per-frame live predictions. Its training dashboard database starts empty; setup imports available training captures into it.

Training entries 2, 3, and 32 were recovered from other local dataset copies after matching their session IDs. Their original metadata and frames are included, and `data/recovered-sessions.json` records the sources. Five older/test rows still have no matching capture folders. These records are preserved with their original identifiers. Live-test entry 1 has metadata but no images in the selected copy. The inventory names each missing record. An integrity check cannot recreate files absent from the source.

Training frame folders also include per-frame labels, sharpness scores, edge overlays, and videos. Brand/material labels are collection metadata. They are not human-verified object boxes, keypoints, or segmentation masks.

## Model contract

The kiosk loads `event_kiosk/models/evergrraw.pt` and `evergredge.pt` with Ultralytics 8.4.84. Both are segmentation models with `Aluminum` and `PET Plastic` classes.

The edge model input is the original BGR frame with green pixels `[0, 230, 80]` at Canny edges after grayscale conversion, a 5×5 Gaussian blur, and Canny thresholds 40/120. It is an edge overlay, not a standalone monochrome edge image. Changing this preprocessing changes the model's input distribution.

For each keyframe the kiosk runs both models. It selects each model's top detection above 0.25 confidence and aggregates class confidence weights across reads. Separate review rules use mean detection confidence (threshold 0.60) and detection rate (threshold 0.50). A high ensemble vote share can coexist with sparse detections and a review flag.

## Hardware acceptance at the receiving site

After the automated checks pass, connect the intended camera and run one Training capture, one Developer Live AI Test, and one Public capture. Verify saved frames, labels, the displayed verdict, and review handling. Unplug/replug the camera and test the refresh/restart flow. Confirm the field of view and lighting match the model's training conditions.

Automated checks do not establish held-out accuracy or verify the receiving site's camera, lighting, chute, or physical sorter. Those require acceptance with the actual equipment and separately held-out throws.

## Updating dependencies or models

Keep the paired model hashes and preprocessing contract with each version. Run the full integrity check before editing shipped assets. Test dependency updates in a new virtual environment and run the regression suite plus recorded-video inference before an event. Regenerate the asset manifest only for an intentional new asset version.
