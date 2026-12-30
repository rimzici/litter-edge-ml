# Execution Plan — `litter-edge-ml`

**Strategic Architecture Plan (`v2.1`):** [../plans/EDGE_LITTER_DISTILLATION_PLAN.md](../plans/EDGE_LITTER_DISTILLATION_PLAN.md)  
**Model & Hardware Matrix:** [MODEL_REGISTRY.md](MODEL_REGISTRY.md) · [../configs/models.yaml](../configs/models.yaml)

## 1. Objective
Train and deploy a permissive, high-recall 3-class edge litter detector (`0: person`, `1: vehicle`, `2: litter`) paired with a continuous ByteTrack + wake-corridor + Stage-3 crop verifier pipeline on the lowest-cost indoor edge setup (**Pi 5 + Hailo-8/8L/10H** CNN track OR **Jetson Orin Nano / x86** RF-DETR track).

## 2. Current Verified State
- **Active Dataset:** Permissive Dataset **`v6`** (`18,193` train, `1,236` val, `1,628` test; `leakage_check=PASSED`; DVC-tracked at `data/datasets/v6.dvc`; report at [benchmarks/dataset_v6_report.md](benchmarks/dataset_v6_report.md)).
- **Flagship Model (`jetson_orin_nano` / `mac_mps_dev`):** `rfdetr_small_512` (`exp_010_rfdetr_small_v6_512`, `Apache-2.0`, `mAP50=0.719`, `Litter AP50=0.599`, `F1=0.610 @ conf=0.35`, `FPPI=0.172`, `combined_worst=0.682`, FP16 ONNX `54.85 MB` `IoU=0.987`). Validated live on MacBook webcam (`7/7` drops, `0` false alerts, `7.6–9.3 FPS`).
- **Compact Model (`jetson_orin_nano` / `mac_mps_dev`):** `rfdetr_nano_384_robust` (`exp_009_rfdetr_nano_v6_robust`, `Apache-2.0`, `384×384`, `combined_worst=0.651`, FP16 ONNX `51.67 MB`).
- **Planned Hailo CNN Candidate (`rpi5_hailo10h`):** `yolox_s_hailo_v6` (`Apache-2.0`, 100% CNN, P3–P5).
- **Consolidation & Hygiene:** Multi-hardware registry (`configs/models.yaml` + `configs/hardware/`), organized `docs/{benchmarks,archive,journal}/` and `experiments/<run_id>/reports/`, and automated checker (`scripts/repo_hygiene.py --check`).

## 3. Phase 1 Validation Roadmap (Zero Hardware Spend Before Gate Passes)
1. **Capture target gate geometry (`30 min`):** Record `5–10 min` from the actual `2.5–3.5 m` front-gate angle (day + dusk) with `10` staged drops and `10` non-drops.
2. **Parallel track benchmark (`1 day`):**
   - Implement `5s` moving-vehicle wake corridor + shadow-filtered `MOG2` static-diff catcher (with `0.5s` AEC settle + luma-delta spawn pause).
   - Compare `rfdetr_small_512` (`exp_010`) vs permissive 100% CNN `yolox_s_hailo_v6` (`Apache-2.0`, trained on `v6` + `edge_robust`) on the real gate clips with `--zoom-cascade`.
3. **Stage-3 crop verifier simulation on Mac (`0.5 day`):** Benchmark **Option A** (4-bit `Qwen2-VL-2B` / `Qwen2.5-VL-3B` 2-crop or `4×` zoomed panel at `336×336`) vs **Option C** (Cloud VLM API).
4. **Hardware purchase gate (`0.5 day`):** If choosing Hailo, verify x86 DFC INT8 `.hef` compilation (`<3%` mAP drop on `1,024` calibration images) before ordering hardware.
