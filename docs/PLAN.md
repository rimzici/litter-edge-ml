# Execution Plan — `litter-edge-ml`

## 1. Objective
Train and evaluate a lightweight, accurate 3-class edge detector (`0: person`, `1: vehicle`, `2: litter`) feeding a ByteTrack + instant drop-triggered two-tier alerting pipeline (`TIER1_LITTER_DROPPED`, `TIER2A_CONFIRMED_ABANDONED`, `TIER2B_CANCELLED_PICKED_UP`) deployed on Raspberry Pi 5 + Hailo AI HAT+, NVIDIA Jetson Orin Nano, and live Apple Silicon webcams (`device=mps`).

## 2. Architecture
- **Model-Agnostic Detector Layer (`scripts/detectors/`):**
  - `BaseDetector` interface + `create_detector(..., backend="auto" | "<name>")` registry.
  - Built-in plugins: `rfdetr` (`Apache-2.0`), `onnx`, and `ultralytics`.
  - Downstream evaluation (`eval_quality_stress.py`, `eval_inference_tuning.py`), tiled inference (`predict_tiled.py`), parity checking (`verify_onnx_parity.py`), and live tracking (`live_litter_detector.py`) depend strictly on `BaseDetector`.
- **Zero-Copy COCO Exporter (`scripts/export_dataset_coco.py`):**
  - Converts YOLO split layouts to Roboflow/COCO JSON annotations via symlinks for transformer/DETR trainers without duplicating images.
- **Live Two-Tier Tracking Pipeline (`scripts/live_litter_detector.py`):**
  - ByteTrack + spatial track-ID continuity, static background warmup & vehicle filter, upper-body + seated carried-item suppression, optional ROI polygon, `--zoom-cascade`, HUD, audio alerts, and session recording.

## 3. Dataset `v6` (Permissive, Leakage-Proof)
- **Sources (`13,248` surviving real images after dedup):**
  - `plitterstreet` (`CC BY 4.0`, `4,986`), `plastopol` (`CC BY 4.0`, `2,399`), `openimages_ccby` (`CC BY 4.0` anns / `CC BY 2.0` & PD imgs, `1,981`), `taco_kaggle` (`CC BY 4.0`, `1,492`), `garbage_detection_6cls` (`CC BY 4.0`, `982`), `uavvaste_hf` (`Apache-2.0` / `CC BY 4.0`, `772`), `coco_val2017_comm` (`CC BY 4.0` anns / license IDs `{4, 7, 8}`, `636`).
- **Auto-Labeling:** Cached `RFDETRBase` (`Apache-2.0`) teacher fills missing `person`/`vehicle` boxes on litter imagery (`data/cache/teacher_rfdetr/`).
- **Splits (`leakage_check=PASSED`, `8,764` groups, `val_test_crop_count=0`, `val_test_synthetic_count=0`):**
  - `train`: `18,193` (`10,384` real + `5,009` native `960×960` crops + `2,000` `syn_ctx_*` + `800` `syn_env_*`).
  - `val`: `1,236` (`100%` real).
  - `test`: `1,628` (`100%` real).
- **Storage:** DVC-tracked at `data/datasets/v6.dvc` (remote `t7storage`); zero-copy COCO layout at `data/datasets/v6_coco/`.

## 4. Current Roadmap
1. **Completed:** Environment setup on T7 SSD (`activate.sh` including `RF_HOME` / `XDG_CACHE_HOME`), `BaseDetector` plugin architecture, live webcam hardening, Dataset `v6` build & `v6_coco` export, full test suite (`274 passed`).
2. **In Progress — `exp_008_rfdetr_nano_v6` Smoke & Training:**
   - Timed 1-epoch `RFDETRNano` MPS smoke test (`batch_size=8`, `grad_accum_steps=2`, `num_workers=2`, `persistent_workers=True`, fixed `384×384`).
   - Verify fine-tuned `class_id` outputs are strictly 0-indexed (`{0, 1, 2}`).
   - Full `RFDETRNano` training run on `data/datasets/v6_coco` with EMA and early stopping.
3. **Next — ONNX Export, Parity & Benchmark:**
   - Export static ONNX for `exp_008_rfdetr_nano_v6` and verify CPU parity against PyTorch on `v6 test`.
   - Run full `v6 test` (`1,628` images) + 300-image 5-profile quality-stress evaluation across `exp_008_rfdetr_nano_v6` and existing checkpoints.
   - Generate comparison report in `docs/benchmark_v6_rfdetr_vs_yolo26.md` and update `README.md` / `docs/JOURNAL.md`.
   - Prepare INT8 calibration & deploy compiled artifacts to Hailo AI HAT+ / Jetson Orin Nano.
