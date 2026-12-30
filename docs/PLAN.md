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
1. **Completed:** Environment setup on T7 SSD (`activate.sh`), `BaseDetector` plugin architecture (auto-variant `RFDETRDetector` + `EDGE_ROBUST_RFDETR_AUG_CONFIG` + 2-output DETR `ONNXDetector`), live webcam hardening, Dataset `v6` & `v6_coco`, **`exp_008_rfdetr_nano_v6`** (`384×384`), threshold sweep (`scripts/sweep_eval_thresholds.py`) & recorded-webcam replay, **`exp_009_rfdetr_nano_v6_robust`** (`384×384` + `edge_robust`), **`exp_010_rfdetr_small_v6_512`** (`512×512` + `edge_robust`, new flagship: **`mAP50=0.719`, `Litter AP50=0.599`, `F1=0.610 @ 0.35`, `combined_worst=0.682`**), live MacBook webcam validation (**`7/7` drops detected, `0` false alerts**, `7.6–9.3 FPS`), `onnxslim` + FP16 conversion (`scripts/optimize_onnx_edge.py`, `2.12×` smaller, `IoU=0.987–0.988`), permissive `exports/int8_calib_v6_600`, updated `exports/compile_jetson_trt.sh` & `exports/compile_hailo_hef.sh`, and legacy dataset cleanup (`v1`–`v5` and non-allowlisted raw archives removed).
2. **Next — Optimization & Edge Deployment:**
   - Wire `optimize_for_inference()` into `scripts/detectors/rfdetr_adapter.py` for higher live MPS FPS if needed.
   - Run outdoor CCTV test with `exp_010_rfdetr_small_v6_512` (`--actor-classes all --zoom-cascade`).
   - Compile `exp_010_rfdetr_small_v6_512_fp16.onnx` (`54.85 MB`) and/or `exp_009_rfdetr_nano_v6_robust_fp16.onnx` (`51.67 MB`) with TensorRT on NVIDIA Jetson Orin Nano using `exports/compile_jetson_trt.sh`.
