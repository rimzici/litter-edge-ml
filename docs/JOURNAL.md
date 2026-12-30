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

---

## `exp_008_rfdetr_nano_v6` — Training, ONNX Export & 3-Way `v6 test` Benchmark

- **Timestamp:** `2026-12-29T19:28+05:30`
- **Stage / Run ID:** `exp_008_rfdetr_nano_v6`
- **Hypothesis / Objective:** Train a permissive `Apache-2.0` `RFDETRNano` (`384×384`) detector on Dataset `v6` (`18,193` train, `1,236` val, `1,628` test), add automatic variant detection and 2-output DETR ONNX decoding to our model-agnostic `scripts/detectors/` plugins, verify CPU parity, and benchmark head-to-head against `exp_006_yolo26n_v4_960` and `exp_007_yolo26s_v5_960` on held-out `v6 test` + 5-profile quality stress.
- **Actions Taken:**
  - Verified 1-epoch smoke test (`45.98 min`, `Val EMA mAP50=0.6664 / mAP50:95=0.4671`) and confirmed exact 0-indexed class alignment (`[0, 1, 2]` = `['person', 'vehicle', 'litter']`).
  - Trained `exp_008_rfdetr_nano_v6` on `data/datasets/v6_coco` (`batch_size=8`, `grad_accum_steps=2`, `num_workers=2`, `persistent_workers=True`, fixed `384×384`, `lr=1e-4`, `use_ema=True`, `early_stopping_patience=4`, `seed=42`). Stopped at Epoch 6 (`4h 29m` total); best checkpoint copied to `weights/best.pth` (`115 MB`, SHA256-verified) and bulky intermediate `.ckpt`/EMA files removed.
  - Updated `scripts/detectors/rfdetr_adapter.py` to auto-read `training_config.json` (`model_name`/`model_config_type`/`num_classes`).
  - Exported static opset-17 ONNX (`weights/exp_008_rfdetr_nano_v6.onnx`, `109.56 MB`, input `input [1, 3, 384, 384]`, outputs `dets [1, 300, 4]` & `labels [1, 300, 4]`), implemented `preprocess_detr_image()` + `decode_onnx_detr_outputs()` with automatic 2-output dispatch in `scripts/detectors/onnx_adapter.py`, and added 3 unit tests in `tests/test_detectors.py`.
  - DVC-added and pushed `best.pth` and `exp_008_rfdetr_nano_v6.onnx` (`2 files pushed` to local `t7storage`).
  - Ran full `v6 test` (`1,628` images) + 300-image source-stratified 5-profile quality stress across `exp_008`, `exp_006`, and `exp_007`; wrote [docs/benchmark_v6_rfdetr_vs_yolo26.md](benchmark_v6_rfdetr_vs_yolo26.md).
- **Metrics / Findings:**
  - **Best `v6 val` (Epoch 2 EMA):** `mAP50=0.6870`, `mAP50:95=0.4786`, `mAP75=0.4855`, `mAR@500=0.6290`, `F1=0.6776` (`P=0.7480`, `R=0.6288`).
  - **ONNX CPU parity (10 stratified `v6 test` imgs @ `conf=0.25`):** `TP=156, FP=6, FN=4`, **`P=0.9630, R=0.9750, F1=0.9689, mean_iou=0.9885`** (`pt_cpu=44.31 ms/img`, `onnx_cpu=82.46 ms/img`).
  - **Full `v6 test` (`1,628` imgs, `eval_conf=0.25`):**
    - `exp_008_rfdetr_nano_v6` (`384`): **`mAP50=0.684`** (`person=0.629`, `vehicle=0.882`, `litter=0.540`, `P=0.503, R=0.598, F1=0.546`, **`SmallR=0.520`**, `FPPI=0.632`, `50.0 s`).
    - `exp_007_yolo26s_v5_960` (`960`): `mAP50=0.639` (`person=0.486`, `vehicle=0.846`, **`litter=0.585`**, **`P=0.721`**, `R=0.466`, **`F1=0.566`**, `SmallR=0.452`, **`FPPI=0.172`**, `38.0 s`).
    - `exp_006_yolo26n_v4_960` (`960`): `mAP50=0.613` (`person=0.480`, `vehicle=0.806`, `litter=0.554`, **`P=0.721`**, `R=0.433`, `F1=0.541`, `SmallR=0.372`, `FPPI=0.230`, **`22.6 s`**).
  - **300-img 5-profile stress (`clean` → `combined_worst`):** `exp_008`: **`0.661 → 0.634`** (`compressed_480p=0.666`, `motion_blur=0.591`, `low_light_ir=0.588` / `litter=0.381`); `exp_007`: `0.636 → 0.581`; `exp_006`: `0.624 → 0.535`.
  - **Takeaway:** `RFDETRNano @ 384` dominates recall, small-object recall (`+6.8 pts` vs `exp_007 @ 960`), and blur/compression robustness; training without `edge_robust` pixel degradations left `low_light_ir` litter AP50 weaker (`0.381` vs `0.420/0.428`), and `conf=0.25` yields higher FPPI (`0.632`). Note teacher-family alignment on `v6` actor labels when comparing `person`/`vehicle` AP50 cross-family.
- **Next Step:** Sweep `eval_conf` (`0.30..0.55`) on `exp_008`, train `exp_009_rfdetr_nano_v6_robust` with `edge_robust` pixel augmentations, test `exp_008` in live webcam pipeline (`--zoom-cascade`), and plan FP16/INT8 quantization for edge deployment.

---

## Overnight Sweep — `exp_008` Sweep/Replay, `exp_009` Robust, `exp_010` Small `512×512`, FP16 ONNX & `v6` Calibration

- **Timestamp:** `2026-12-30T08:37+05:30`
- **Stage / Run ID:** `overnight-sweep-exp009-exp010`
- **Hypothesis / Objective:** Execute the full 4-step improvement loop overnight without pausing: (1) calibrate `exp_008` confidence threshold + replay recorded webcam session, (2) fine-tune `exp_009_rfdetr_nano_v6_robust` with `edge_robust` pixel degradations to close the `low_light_ir` litter gap, (3) train `exp_010_rfdetr_small_v6_512` at `512×512` with `edge_robust` to surpass `exp_007 @ 960` on human-annotated `Litter AP50`, and (4) slim/quantize top ONNX models to FP16 + rebuild permissive `v6` INT8 calibration set.
- **Actions Taken:**
  - Created `scripts/sweep_eval_thresholds.py` (+3 tests), `scripts/optimize_onnx_edge.py` (+2 tests), added `EDGE_ROBUST_RFDETR_AUG_CONFIG` to `scripts/detectors/rfdetr_adapter.py` (+1 test, verified building all 10 Albumentations transforms inside `rfdetr`).
  - Replayed `experiments/live_recordings/session_20261228_145111/recording.mp4` with `exp_008` at `--conf 0.40 --litter-conf 0.40 --actor-classes person --zoom-cascade`: PT (`600` frames MPS) and ONNX (`200` frames CPU) both exited cleanly with `0` false alerts.
  - Trained `exp_009_rfdetr_nano_v6_robust` (`384×384`, fine-tuned from `exp_008`, `5` ep, `3h 44m`), cleaned intermediate `.ckpt`/EMA files, exported FP32 + slimmed FP16 ONNX, verified parity, DVC-pushed, ran full `v6 test`, 300-img 5-profile stress, and threshold sweep.
  - Trained `exp_010_rfdetr_small_v6_512` (`512×512`, `batch_size=4, grad_accum_steps=4`, `5` ep, `5h 57m`, zero OOM), cleaned intermediate `.ckpt`/EMA files, exported FP32 + slimmed FP16 ONNX, verified parity, DVC-pushed, ran full `v6 test`, 300-img 5-profile stress, and threshold sweep.
  - Built permissive `exports/int8_calib_v6_600` (`600` images: `480` clean + `120` degraded across all 7 `v6` sources) and updated `exports/compile_jetson_trt.sh` with `INPUT_NAME`/`MODEL_TAG`/`CALIB_DIR`.
- **Metrics / Findings:**
  - **`exp_008` threshold sweep (`1,628` imgs):** best Litter F1 `0.572 @ 0.35` (`FPPI=0.261`), low-FPPI `0.40` (`F1=0.550, FPPI=0.192`).
  - **`exp_009_rfdetr_nano_v6_robust` (`384`):** Best Ep 2 EMA `v6 val mAP50=0.6889 / 50:95=0.4800 / 75=0.4945`. Full `v6 test @ 0.25`: `mAP50=0.682`, `Litter AP50=0.544`, `SmallR=0.537`, `FPPI=0.467` (`-26%` vs `exp_008`). Optimal `conf=0.35`: `Litter P=0.665 / R=0.508 / F1=0.576 / FPPI=0.245`. Stress `low_light_ir` litter jumped **`0.381 → 0.423` (`+4.2 pts`)**; `combined_worst=0.651`. ONNX FP32 parity `P=1.000, R=0.963, IoU=0.993`; FP16 `51.67 MB` (`2.12×`), parity `P=0.987, R=0.987, IoU=0.988`.
  - **`exp_010_rfdetr_small_v6_512` (`512`, NEW FLAGSHIP):** Best Ep 5 EMA `v6 val mAP50=0.7215 / 50:95=0.5130 / 75=0.5319 / F1=0.7101`. Full `v6 test @ 0.25`: **`mAP50=0.719`**, `person=0.656`, `vehicle=0.901`, **`Litter AP50=0.599`** (beats `exp_007 @ 960`'s `0.585`), **`SmallR=0.611`** (`+15.9 pts` vs `exp_007`), `FPPI=0.295`. Optimal **`conf=0.35`**: **`Litter P=0.674 / R=0.557 / F1=0.610 / SmallR=0.504 / FPPI=0.172`**. Stress (`clean → combined_worst`): **`0.721 → 0.682`** (`motion_blur=0.666`, `low_light_ir=0.662` / litter `0.473`). ONNX FP32 parity `P=0.978, R=0.978, IoU=0.988`; FP16 **`54.85 MB`** (`2.12×`), parity **`P=0.989, R=1.000, IoU=0.987`**.
- **Next Step:** Run live webcam test with `exp_010_rfdetr_small_v6_512` (`--conf 0.35 --litter-conf 0.35 --zoom-cascade --actor-classes person`) and compile `exp_010_rfdetr_small_v6_512_fp16.onnx` with TensorRT on Jetson Orin Nano.

---

## Live Webcam Validation (`exp_010_rfdetr_small_v6_512`) & Workspace Cleanup

- **Timestamp:** `2026-12-30T09:32+05:30`
- **Stage / Run ID:** `live-webcam-exp010-validation`
- **Hypothesis / Objective:** Validate flagship permissive detector `exp_010_rfdetr_small_v6_512` (`Apache-2.0`, `512×512`) live on MacBook webcam using the swept operating point (`--conf 0.35 --litter-conf 0.35 --actor-classes person --zoom-cascade --sound`).
- **Actions Taken:**
  - Ran interactive live webcam test (`experiments/live_recordings/session_20261230_092918`, `82 MB` `recording.mp4`, `14` alert snapshots, `events.jsonl`) and visually inspected all Tier 1 alert snapshots.
  - Tightened `.gitignore` for all local-only files (`*.pth`, `*.ckpt`, `data/.metadata_never_index`, `data/cache/`, `experiments/_smoke*`, `experiments/*/predictions.json`, `experiments/live_recordings/`, `experiments/predict_user_sample/`, `notes.txt`).
  - Deleted all non-allowlisted raw datasets/zips, legacy processed datasets `v1`–`v5`, legacy `data/cache/teacher_yolo26x`, old `exports/int8_calib_600`, and legacy Git pointers/configs (`v1..v5.dvc`, `dataset_v1..v5.yaml`, `int8_calib_600/calibration_manifest.json`), then ran `dvc gc -w -c -f` to reclaim SSD space while keeping `v6` and all tracked experiments intact.
- **Metrics / Findings:**
  - **Live webcam detection:** **7 / 7 real drops detected (`100%` precision, `0` false alerts)** across shuttlecock drops (bottom-edge peek `#7` @ `0.37`, floor `#41` @ `0.68→0.80`, zoom-cascade handoff `#50→#100031` @ `0.48→0.67`, top-down `#56` `47×48px` @ `0.53`, standing `#63` @ `0.53`) and tiny white paper strips (`#75` `46×21px` @ `0.46`, `#82` `49×21px` @ `0.71`) on speckled granite tile.
  - **Two-tier alerting:** `4` `TIER2B_CANCELLED_PICKED_UP` (`3.0–4.5s`) and `3` `TIER2A_CONFIRMED_ABANDONED` (`5.0–5.1s`).
  - **False-positive guards:** Seated lap fold `#100009` cleanly suppressed as `CARRIED` while real bottom-edge drop `#7` still alerted; office chair produced `0` false positives.
  - **Throughput:** `7.6–9.3 FPS` on M3 Pro MPS (`512×512` + `--zoom-cascade` second pass).
- **Next Step:** Optional `optimize_for_inference()` speedup in `scripts/detectors/rfdetr_adapter.py`, outdoor CCTV testing, and NVIDIA Jetson Orin Nano TensorRT compilation via `exports/compile_jetson_trt.sh`.

---

## `v2.1` Plan Update, Multi-Hardware Model Registry & Anti-Bloat Reorganization

- **Timestamp:** `2026-12-30T15:02+05:30`
- **Stage / Run ID:** `repo-reorg-v2.1`
- **Hypothesis / Objective:** Update `plans/EDGE_LITTER_DISTILLATION_PLAN.md` to validated `v2.1`, organize docs/plans/per-run reports for multi-hardware scaling (parallel Hailo CNN vs Jetson/x86 RF-DETR tracks), and introduce automated anti-bloat guardrails.
- **Actions Taken:**
  - Updated `plans/EDGE_LITTER_DISTILLATION_PLAN.md` to `v2.1` with 5 review fixes (strict Hailo CNN vs Jetson DETR track split, Phase-2+ Binary CNN verifier note, `0.5s` AEC settle + luma-delta spawn pause, `MOG2` shadow/chroma/wake/Stage-3 gating, neutral licensing wording). Moved past reviews into `plans/reviews/`.
  - Added declarative multi-hardware registry: `configs/hardware/{jetson_orin_nano,rpi5_hailo10h,mac_mps_dev}.yaml`, `configs/models.yaml`, `docs/MODEL_REGISTRY.md`, and YAML profile loader helpers (`load_model_registry`, `list_model_profiles`, `load_model_profile`, `create_detector_from_profile`) in `scripts/detectors/registry.py` (+1 test).
  - Reorganized `docs/`: cross-model docs → `docs/benchmarks/`, superseded `v2`–`v5` reports → `docs/archive/`, per-run `v6` stress/sweep reports → `experiments/<run_id>/reports/`, added `docs/journal/README.md` (`<= 300`-line rotation policy), removed stray `bus.jpg` and `experiments/detect/`.
  - Built `scripts/repo_hygiene.py` (+4 tests) and documented the Multi-Hardware Scaling & Anti-Bloat Protocol in `AGENTS.md`; updated `docs/PLAN.md` and `README.md`.
- **Metrics / Findings:** `python3 scripts/repo_hygiene.py --check` passed; all links updated; zero excluded wording.
- **Next Step:** Execute `v2.1` Phase 1 validation (capture `5–10 min` real front-gate video, implement `5s` vehicle wake corridor + `MOG2` static-diff catcher, benchmark `yolox_s_hailo_v6` vs `rfdetr_small_512`, and test Stage-3 `Qwen2-VL-2B` / `Qwen2.5-VL-3B` `336×336` crops on Mac).

---

## Plan `v2.1` Implementation — Batches 1–3 (`exp_011_yolox_s_v6_640` + `edge_runtime/` Mac Simulator)

- **Timestamp:** `2026-12-30T18:36+05:30`
- **Stage / Run ID:** `v2.1-batches-1-2-3` / `exp_011_yolox_s_v6_640`
- **Hypothesis / Objective:** Execute all three Plan `v2.1` implementation batches continuously: (1) upgrade Stage-2 runtime engine & add deterministic event-level video evaluator + `v6` real-only ablation exporter, (2) build a permissive `Apache-2.0` 100% CNN Hailo baseline (`YOLOX-S` P3–P5) and benchmark against flagship `exp_010_rfdetr_small_v6_512`, and (3) build the composable `edge_runtime/` daemon, `MockLEDController`, async `336×336` Stage-3 verifier, human-in-the-loop `EventStore`, and FastAPI `:8000` Web UI.
- **Actions Taken:**
  - **Batch 1 (`WS-1` + `WS-0`):** Added `scripts/static_diff_catcher.py` (shadow-filtered `MOG2` + HSV chroma/Sobel gradient delta + AEC settle guard), upgraded `scripts/live_litter_detector.py` (`5s` moving-vehicle wake corridor, `1.5s` occlusion grace, luma-delta spawn pause, gated `MOG2` diff blobs tagged `requires_stage3=True`, `--profile` / `--use-onnx` / `--enable-static-diff`), added optional `optimize_for_inference()` toggle in `scripts/detectors/rfdetr_adapter.py`, added `scripts/eval_video_events.py`, and exported zero-copy `data/datasets/v6_real_only/` (`15,393` train / `2,800` synthetics excluded) via `scripts/export_v6_ablation_subset.py`.
  - **Batch 2 (`WS-2`):** Implemented pure-PyTorch `Apache-2.0` `YOLOX-S`/`Tiny` (`scripts/detectors/yolox_model.py`, `scripts/detectors/yolox_adapter.py`) with exact Megvii layer names (`456/462` COCO tensors loaded; only 6 `cls_preds` skipped), BGR`[0,255]`→RGB`[0,1]` stem weight folding (`max_diff < 1e-4`), vectorized SimOTA loss, and `decode_onnx_yolox_output()` in `onnx_adapter.py`. Trained **`exp_011_yolox_s_v6_640`** (`10` ep, `640×640`, `fp32`, `batch=8`, `workers=4`, `mosaic_prob=0.25`, `edge_robust`, `3h 13m` on MPS), deleted `ep7_backup.pth`, exported FP32 (`34.26 MB`) + FP16 slim (`17.20 MB`) ONNX, verified parity, ran full `v6 test` threshold sweep + 300-img 5-profile stress, expanded `exports/int8_calib_v6_1024` (`1,024` images, `20%` degraded), promoted `yolox_s_hailo_v6` to `status: active` in `configs/models.yaml`, and DVC-pushed all 3 artifacts to `t7storage`.
  - **Batch 3 (`WS-3`):** Installed permissive `fastapi`/`uvicorn`/`httpx`/`python-multipart`, built `edge_runtime/{config,rtsp_grabber,ring_buffer,led_controller,stage3_verifier,event_store,pipeline}.py` + `edge_runtime/web_ui/{app.py,static/index.html}` + `scripts/run_edge_runtime.py`. Stage-3 rejections stage strictly in `review_queue/`; `hard_negatives/` receives files only on explicit human `"Mark False Positive"` click.
- **Metrics / Findings:**
  - **`exp_011_yolox_s_v6_640` (`v6 test`, `1,628` real imgs):** `mAP50=0.511` (`person=0.336, vehicle=0.707, litter=0.490`); best Litter F1 **`0.524 @ 0.20`** (`SmallR=0.454, FPPI=0.387`); low-FPPI **`0.30`** (`P=0.656, R=0.423, F1=0.515, FPPI=0.241`). Still climbing monotonically at Ep 10 (`val_mAP50=0.4245`, `loss=4.8520`).
  - **300-img 5-profile stress (`eval_conf=0.25`):** `clean=0.480` → `compressed_480p=0.440`, `motion_blur=0.407`, `low_light_ir=0.388` (`litter=0.322`), `combined_worst=0.430` (`litter=0.415, FPPI=0.221`).
  - **ONNX parity (10 stratified `v6 test` imgs):** PT↔FP32 **`F1=1.000, mean_iou=1.0000`** (`TP=55/55`); FP32↔FP16 slim **`F1=1.000, mean_iou=0.9926`** (`93.9 ms` CPU, `17.20 MB`, `1.99×`).
  - **Decision signal:** Flagship `exp_010_rfdetr_small_v6_512` holds a `+10.9 pt` `Litter AP50` and `+25.2 pt` `combined_worst` lead today; targeting Pi 5 + Hailo-8L/10H warrants a 30–50 ep cloud-CUDA `YOLOX-S` run before committing to Hailo hardware.
- **Next Step:** Record `5–10 min` real `2.5–3.5 m` front-gate video (`10` drops + `10` non-drops), run `scripts/eval_video_events.py` on both tracks, A/B test Stage-3 `Qwen2-VL-2B` / `Qwen2.5-VL-3B` vs Cloud VLM at `336×336`, and pass the hardware purchase gate.
