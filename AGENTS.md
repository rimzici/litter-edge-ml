# Agent Guidelines — `litter-edge-ml`

## Project Goal & Deployment Target
- Train a lightweight edge detector for 3 unified classes:
  - `0: person`
  - `1: vehicle` (merged COCO `bicycle`, `car`, `motorcycle`, `bus`, `truck`)
  - `2: litter`
- Downstream pipeline: ByteTrack + instant drop-triggered two-tier alerting (Tier 1: `LITTER_DROPPED` in 1.5–2s; Tier 2a/2b: `CONFIRMED_ABANDONED` / `CANCELLED_PICKED_UP`) deployed on Raspberry Pi 5 + Hailo AI HAT+ or NVIDIA Jetson Orin Nano.

## Environment & Hardware Rules
- Always run shell commands after `source /Volumes/T7/hobbies/litter-edge-ml/activate.sh`.
- Keep all caches, datasets, weights, and artifacts strictly on `/Volumes/T7/hobbies/`.
- Training device: Apple Silicon MPS (`device=mps`).
- On 18GB unified-memory Apple Silicon Macs, keep batch sizes bounded to avoid unified-memory swap thrashing (e.g., `yolo26s` at `imgsz=960` uses `--batch 4 --workers 2`).
- Pin `albumentations==2.0.8` (`MIT`).
- Wrap long-running preprocessing and training commands with `caffeinate -dims` so macOS does not sleep overnight.
- Always pass absolute `project=/Volumes/T7/hobbies/litter-edge-ml/experiments` to training CLI/API calls to avoid nested output directories.

## Licensing Guidelines
- **Prefer Safer, Permissive Licenses:** Always prefer datasets, pretrained weights, and libraries with permissive licenses (`MIT`, `Apache-2.0`, `BSD-2/3-Clause`, `CC0`, `CC BY 4.0`, `CC BY 2.0`, `Public Domain`).
- **Pre-Ingestion Check:** Before adding any new dataset, pretrained weight, or library, verify its exact license from the upstream source and record it in `README.md` and `docs/PLAN.md`.
- **Library Pins:** Keep `albumentations==2.0.8` (`MIT`). Prefer permissive detector frameworks (e.g., `rfdetr`, `D-FINE`, `RT-DETR`, `YOLOX`).
- **Permissive Allowlist (`v6+` Builds):**
  - Datasets: `pLitterStreet` (`CC BY 4.0`), `PlastOPol` (`CC BY 4.0`), `TACO` (`CC BY 4.0`), `UAVVaste` (`Apache-2.0` / `CC BY 4.0`), `Garbage Classification 6-cls` (`CC BY 4.0`), `Open Images V7` CC BY/PD subset, and `COCO val2017` CC BY/PD subset.
  - Libraries: `albumentations==2.0.8` (`MIT`), `rfdetr` (`Apache-2.0`), `PyTorch`/`TorchVision` (`BSD-3`), `OpenCV` (`Apache-2.0`), `ONNX`/`ONNX Runtime`/`ONNXSlim` (`Apache-2.0`/`MIT`), `ByteTrack` (`MIT`), `lap`/`pycocotools` (`BSD-2`), `DVC` (`Apache-2.0`), `Pillow` (`HPND`), `pytest` (`MIT`).
- **Accurate Attribution:** Always keep accurate attribution and upstream license notices for every dataset and library actually used in code or training.

## ML & Data Standards
- **Zero Data Leakage:** Split by source/prefix and perceptual-hash (`dhash`) near-duplicate clusters—never random adjacent frames and never mixing duplicate Roboflow/Pascal VOC exports.
- **Prevent Catastrophic Forgetting:** Always retain `0: person` and `1: vehicle` alongside `2: litter`. Auto-label missing `person`/`vehicle` using a cached teacher detector, applying per-class greedy NMS (`IoU >= 0.65`) and suppressing boxes overlapping ground-truth `litter` (`IoU >= 0.50`).
- **Evaluation Metrics:** Track frame-level `mAP50`, `mAP50-95`, per-class precision and recall (`person`, `vehicle`, `litter`), confusion matrix failure modes, and small-object performance on held-out `test` splits.
- **Heavy Asset Storage:** Track datasets and checkpoints with DVC (remote `t7storage` on `/Volumes/T7/hobbies/litter-edge-ml/.dvc_storage`). Never commit files >25MB, `.pt`, `.pth`, `.onnx`, `.hef`, `.zip`, `.mp4`, raw images, or `events.out.tfevents*` to Git. Never force-push.

## Token & Delegation Rules
- **Plan First:** Maintain a clear execution plan in `docs/PLAN.md` before modifying code or data.
- **Delegate Routine Work:** Use lightweight (`flash`) subagents with narrow context for dataset scanning scripts, preprocessing boilerplate, `pytest` unit tests, model comparison scripts, and log parsing / markdown table formatting.
- **Reserve Primary Model For:** Architecture decisions, leakage-proof split design, debugging subtle failures, hyperparameter choices, and evaluation analysis.

## Engineering Standards
- Write modular, typed Python scripts in `scripts/` with clean pure functions.
- **Model-Agnostic Architecture Rule:** Never hardcode a detector framework inside evaluation, tiling, parity, or live-tracking scripts. Always register new detectors/frameworks as `BaseDetector` plugins in `scripts/detectors/` (`scripts/detectors/registry.py`) and use `create_detector(..., backend="auto" | "<name>")` so any new edge model drops in with zero downstream changes.
- Cover all preprocessing, deduplication, splitting, and comparison utilities with `pytest` unit tests in `tests/` (positive, negative, and edge cases).
- Run `pytest -v tests/` and confirm all tests pass before executing scripts on real datasets.

## Multi-Hardware Scaling & Anti-Bloat Protocol
- **Model & Hardware Registry:** Register every promoted or candidate model in `configs/models.yaml` (with `license`, `targets`, `status`, and DVC pointers) and every deployment target in `configs/hardware/<target>.yaml`. Instantiate models via `create_detector_from_profile("<name>")` when switching across hardware tracks.
- **No Flat Report Bloat in `docs/`:** Store per-run stress/sweep markdown reports inside `experiments/<run_id>/reports/`. Keep only consolidated cross-model comparisons in `docs/benchmarks/` and superseded legacy reports in `docs/archive/`.
- **Journal Rotation:** Keep `docs/JOURNAL.md` at `<= 300` lines covering the active milestone only; rotate older milestones into `docs/journal/<YYYY-MM>_<milestone>.md` and index them in `docs/journal/README.md`.
- **Disk & Artifact Hygiene:** Delete intermediate `.ckpt` files right after SHA256-verifying `weights/best.*`, keep only the active dataset version (`v6`) on disk + DVC, and run `python3 scripts/repo_hygiene.py --check` before pushing.

## Documentation Protocol
- Keep `docs/PLAN.md` updated with architecture decisions and roadmap changes.
- Append a structured entry to `docs/JOURNAL.md` at every crucial stage with:
  - **Timestamp** (ISO-8601 / local time)
  - **Stage / Run ID**
  - **Hypothesis / Objective**
  - **Actions Taken**
  - **Metrics / Findings**
  - **Next Step**
