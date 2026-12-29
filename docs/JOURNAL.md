# Experiment Journal — `litter-edge-ml`

---

## Baseline — Permissive Dataset `v6` & Model-Agnostic Edge Pipeline

- **Timestamp:** `2026-12-29T13:05+05:30`
- **Stage / Run ID:** `baseline-v6`
- **Hypothesis / Objective:** Establish a clean, reproducible, leakage-proof baseline using permissive datasets (`v6`), a model-agnostic `BaseDetector` plugin architecture, and a hardened live ByteTrack two-tier alerting pipeline ready for `RF-DETR Nano` (`Apache-2.0`) training and benchmarking.
- **Actions Taken:**
  - Built unified 3-class edge detection setup (`0: person`, `1: vehicle`, `2: litter`) feeding ByteTrack + drop-triggered two-tier alerting (`TIER1_LITTER_DROPPED`, `TIER2A_CONFIRMED_ABANDONED`, `TIER2B_CANCELLED_PICKED_UP`) for Raspberry Pi 5 + Hailo AI HAT+ and NVIDIA Jetson Orin Nano.
  - Implemented plugin-based detector abstraction in `scripts/detectors/` (`rfdetr`, `onnx`, `ultralytics`) plus zero-copy COCO/Roboflow symlink exporter (`scripts/export_dataset_coco.py`) and unified training CLI (`scripts/train_detector.py`).
  - Assembled Dataset `v6` (`scripts/build_dataset_v6.py`) from 7 allowlisted permissive sources (`plitterstreet`, `plastopol`, `openimages_ccby`, `taco_kaggle`, `garbage_detection_6cls`, `uavvaste_hf`, `coco_val2017_comm`), auto-labeled missing `person`/`vehicle` boxes with cached `RFDETRBase` (`Apache-2.0`, `data/cache/teacher_rfdetr/`), verified `leakage_check=PASSED` (`8,764` groups, `val_test_crop_count=0`, `val_test_synthetic_count=0`), exported `data/datasets/v6_coco/`, and pushed `data/datasets/v6.dvc` to local `t7storage`.
  - Hardened `scripts/live_litter_detector.py` with upper-body (`0.78`) and bottom-cropped seated (`1.0`) carried-item suppression, spatial track-ID continuity across `--zoom-cascade` handoffs, warmup static-vehicle suppression, and `--actor-classes`.
  - Pinned `RF_HOME` and `XDG_CACHE_HOME` under `/Volumes/T7/hobbies/.ml_cache/` in `activate.sh` and verified all unit tests (`pytest -q tests/` → `274 passed`).
- **Metrics / Findings:**
  - **Dataset `v6` splits:** `train=18,193` (`10,384` real + `5,009` native `960×960` crops + `2,000` `syn_ctx_*` + `800` `syn_env_*`; `person=6,099`, `vehicle=4,858`, `litter=80,142`, `bg=325`), `val=1,236` (`100%` real), `test=1,628` (`100%` real).
  - **Zero-copy COCO export:** `data/datasets/v6_coco/` (`skipped_boxes=0` across `train`/`valid`/`test`).
  - **Reference prior `v5 test` baselines:** `exp_007_yolo26s_v5_960` (`all=0.552/0.311`, `person=0.439`, `vehicle=0.654`, `litter=0.564`), `exp_006_yolo26n_v4_960` (`all=0.541/0.296`, `litter=0.599/0.319`).
- **Next Step:** Run optimized 1-epoch `RFDETRNano` MPS smoke test (`batch_size=8`, `grad_accum_steps=2`, `num_workers=2`, fixed `384x384`), verify fine-tuned `class_id` indexing (`{0, 1, 2}`), then train `exp_008_rfdetr_nano_v6`, export ONNX + verify parity, and execute the full `v6 test` + 5-profile quality-stress benchmark.
