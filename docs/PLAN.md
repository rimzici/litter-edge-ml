# Execution Plan — `litter-edge-ml`

**Strategic Architecture Plan (`v2.1`):** [../plans/EDGE_LITTER_DISTILLATION_PLAN.md](../plans/EDGE_LITTER_DISTILLATION_PLAN.md)  
**Model & Hardware Matrix:** [MODEL_REGISTRY.md](MODEL_REGISTRY.md) · [../configs/models.yaml](../configs/models.yaml)

## 1. Objective
Train and deploy a permissive, high-recall 3-class edge litter detector (`0: person`, `1: vehicle`, `2: litter`) paired with a continuous ByteTrack + wake-corridor + Stage-3 crop verifier pipeline on the lowest-cost indoor edge setup (**Pi 5 + Hailo-8/8L/10H** CNN track OR **Jetson Orin Nano / x86** RF-DETR track).

## 2. Current Verified State
- **Active Dataset:** Permissive Dataset **`v6`** (`18,193` train, `1,236` val, `1,628` test; `leakage_check=PASSED`; DVC-tracked at `data/datasets/v6.dvc`; report at [benchmarks/dataset_v6_report.md](benchmarks/dataset_v6_report.md)). Zero-copy real-only ablation subset ready at `configs/dataset_v6_real_only.yaml` (`15,393` train / `2,800` synthetics excluded).
- **Flagship Model (`jetson_orin_nano` / `mac_mps_dev`):** `rfdetr_small_512` (`exp_010_rfdetr_small_v6_512`, `Apache-2.0`, `mAP50=0.719`, `Litter AP50=0.599`, `F1=0.610 @ conf=0.35`, `FPPI=0.172`, `combined_worst=0.682`, FP16 ONNX `54.85 MB` `IoU=0.987`). Validated live on MacBook webcam (`7/7` drops, `0` false alerts, `7.6–9.3 FPS`).
- **Compact Model (`jetson_orin_nano` / `mac_mps_dev`):** `rfdetr_nano_384_robust` (`exp_009_rfdetr_nano_v6_robust`, `Apache-2.0`, `384×384`, `combined_worst=0.651`, FP16 ONNX `51.67 MB`).
- **Hailo 100% CNN Baseline (`rpi5_hailo10h`):** `yolox_s_hailo_v6` (`exp_011_yolox_s_v6_640`, `Apache-2.0`, pure-PyTorch `P3–P5` port, 10 ep @ `640×640` `edge_robust`, `mAP50=0.511`, `Litter AP50=0.490`, `F1=0.524 @ 0.20`, `FPPI=0.241 @ 0.30`, `combined_worst=0.430`, FP16 ONNX **`17.20 MB`**, PT↔ONNX parity `F1=1.000, IoU=1.0000`). Still climbing monotonically at Ep 10.
- **v2.1 Runtime & Simulator Complete:**
  - `scripts/static_diff_catcher.py` (shadow/chroma/gradient-filtered `MOG2` + AEC settle guard) and upgraded `scripts/live_litter_detector.py` (`5s` moving-vehicle wake corridor, `1.5s` occlusion grace, luma-delta spawn pause, gated MOG2 diff, `--profile` / `--use-onnx`).
  - `scripts/eval_video_events.py` (deterministic event-level clip evaluator) and `exports/int8_calib_v6_1024` (`1,024` source-stratified permissive `v6` images).
  - `edge_runtime/` package (zero-lag RTSP grabber + 5s freeze watchdog, 10s RAM ring buffer, `MockLEDController` / `PiGPIOLEDController`, async `336×336` Stage-3 dual-crop & `4×` zoom-panel verifier, human-in-the-loop `EventStore`, FastAPI `:8000` Web UI) + `scripts/run_edge_runtime.py`.
- **Consolidation & Hygiene:** Multi-hardware registry (`configs/models.yaml` + `configs/hardware/`), organized `docs/{benchmarks,archive,journal}/` and `experiments/<run_id>/reports/`, and automated checker (`scripts/repo_hygiene.py --check`).

## 3. Remaining Phase 1 Gate (Zero Hardware Spend Before Gate Passes)
1. **Capture target gate geometry (`30 min`):** Record `5–10 min` from the actual `2.5–3.5 m` front-gate angle (day + dusk) with `10` staged drops and `10` non-drops.
2. **Score both tracks on real gate clips (`scripts/eval_video_events.py`):** Compare `rfdetr_small_512` (`exp_010`) vs `yolox_s_hailo_v6` (`exp_011`, and decide if 30–50 ep cloud-CUDA `YOLOX-S` training is worth closing the `-10.9 pt` Litter AP50 gap vs choosing Jetson/x86).
3. **Stage-3 `336×336` A/B on real drop crops:** Benchmark **Option A** (local `Qwen2-VL-2B` / `Qwen2.5-VL-3B`) vs **Option C** (Cloud VLM API) via `edge_runtime/stage3_verifier.py`.
4. **Hardware purchase gate (`0.5 day`):** If choosing Hailo, verify x86 DFC INT8 `.hef` compilation (`<3%` mAP drop on `exports/int8_calib_v6_1024`) before ordering hardware.
