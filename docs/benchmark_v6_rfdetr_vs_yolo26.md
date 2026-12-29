# Dataset `v6` 3-Way Benchmark: `RFDETRNano` vs `YOLO26n` vs `YOLO26s`

Evaluated on the strictly held-out, 100%-real **Dataset `v6 test`** split (`1,628` images across 7 permissive sources: `plitterstreet`, `plastopol`, `openimages_ccby`, `taco_kaggle`, `garbage_detection_6cls`, `uavvaste_hf`, `coco_val2017_comm`; `leakage_check=PASSED`, `val_test_crop_count=0`, `val_test_synthetic_count=0`).

---

## 1. Training Summary — `exp_008_rfdetr_nano_v6`

| Parameter | Value |
| --- | --- |
| **Model / License** | `RFDETRNano` (`Apache-2.0`, `30.2M` params, `DINOv2` windowed small encoder) |
| **Dataset** | `data/datasets/v6_coco` (`18,193` train, `1,236` val, `1,628` test) |
| **Resolution / Batch** | Fixed `384×384`, `batch_size=8`, `grad_accum_steps=2` (eff. batch `16`) |
| **Optimizer / LR** | `AdamW`, `lr=1e-4`, `lr_encoder=1.5e-4`, `use_ema=True` |
| **Epochs / Stopping** | `6` epochs run (`early_stopping_patience=4`, best **Epoch 2 EMA**) |
| **Wall Time (M3 Pro MPS)** | `4h 29m` (`16,137.1 s`, `~45 min/epoch`) |
| **Best `v6 val` (EMA)** | `mAP50=0.6870`, `mAP50:95=0.4786`, `mAP75=0.4855`, `mAR@500=0.6290`, `F1=0.6776` (`P=0.7480`, `R=0.6288`) |

### Per-Epoch Validation Trajectory (`v6 val`, EMA)

| Epoch | Step | `mAP50` | `mAP50:95` | `mAP75` | `mAR@500` | `F1` | `Precision` | `Recall` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,137 | 0.6703 | 0.4726 | 0.4820 | 0.6242 | 0.6628 | 0.6941 | 0.6398 |
| **2 (best)** | **2,275** | **0.6870** | **0.4786** | 0.4855 | **0.6290** | 0.6776 | 0.7480 | 0.6288 |
| 3 | 3,413 | 0.6858 | 0.4765 | 0.4861 | 0.6229 | **0.6839** | **0.7525** | 0.6335 |
| 4 | 4,551 | 0.6795 | 0.4677 | **0.4867** | 0.6177 | 0.6811 | 0.7303 | 0.6445 |
| 5 | 5,689 | 0.6832 | 0.4686 | 0.4801 | 0.6159 | 0.6793 | 0.6953 | **0.6688** |
| 6 | 6,827 | 0.6803 | 0.4666 | 0.4797 | 0.6188 | 0.6771 | 0.7333 | 0.6352 |

---

## 2. Full `v6 test` Benchmark (`1,628` Real Images, `eval_conf=0.25`)

Evaluated via `scripts/eval_quality_stress.py --profiles clean --conf 0.001 --eval-conf 0.25 --device mps`:

| Model | Backend / `imgsz` | `mAP50` (all) | `Person AP50` | `Vehicle AP50` | `Litter AP50` | `Litter P` | `Litter R` | `Litter F1` | `Small Litter R` | `Hard-Neg FPPI` | Full-Test Time |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`exp_008_rfdetr_nano_v6`** | `rfdetr` @ `384` | **0.684** | **0.629** | **0.882** | 0.540 | 0.503 | **0.598** | 0.546 | **0.520** | 0.632 | `50.0 s` (`30.7 ms/img`) |
| **`exp_007_yolo26s_v5_960`** | `ultralytics` @ `960` | 0.639 | 0.486 | 0.846 | **0.585** | **0.721** | 0.466 | **0.566** | 0.452 | **0.172** | `38.0 s` (`23.3 ms/img`) |
| **`exp_006_yolo26n_v4_960`** | `ultralytics` @ `960` | 0.613 | 0.480 | 0.806 | 0.554 | **0.721** | 0.433 | 0.541 | 0.372 | 0.230 | **`22.6 s`** (`13.9 ms/img`) |

---

## 3. 300-Image Source-Stratified 5-Profile Quality Stress (`seed=42`, `eval_conf=0.25`)

Full per-model scorecards: [quality_stress_v6_exp008_rfdetr.md](quality_stress_v6_exp008_rfdetr.md), [quality_stress_v6_exp006.md](quality_stress_v6_exp006.md), [quality_stress_v6_exp007.md](quality_stress_v6_exp007.md).

### Overall `mAP50` Across Degradation Profiles

| Profile | `exp_008_rfdetr_nano_v6` (`384`) | `exp_006_yolo26n_v4_960` (`960`) | `exp_007_yolo26s_v5_960` (`960`) |
| --- | ---: | ---: | ---: |
| `clean` | **0.661** | 0.624 | 0.636 |
| `compressed_480p` | **0.666** | 0.586 | 0.607 |
| `motion_blur` | **0.591** | 0.488 | 0.525 |
| `low_light_ir` | **0.588** | 0.540 | 0.558 |
| `combined_worst` | **0.634** | 0.535 | 0.581 |

### `Litter AP50` & `Hard-Neg FPPI` Across Degradation Profiles

| Profile | `exp_008` Litter AP50 / FPPI | `exp_006` Litter AP50 / FPPI | `exp_007` Litter AP50 / FPPI |
| --- | :---: | :---: | :---: |
| `clean` | 0.528 / 0.651 | 0.552 / 0.302 | **0.561 / 0.186** |
| `compressed_480p` | 0.510 / 0.767 | 0.506 / **0.267** | **0.523** / 0.337 |
| `motion_blur` | **0.416** / 0.419 | 0.371 / 0.384 | 0.411 / **0.244** |
| `low_light_ir` | 0.381 / 0.663 | **0.428 / 0.244** | 0.420 / 0.326 |
| `combined_worst` | 0.484 / 0.814 | 0.469 / 0.419 | **0.490 / 0.384** |

---

## 4. ONNX Export & CPU Parity (`exp_008_rfdetr_nano_v6`)

Exported via `RFDETRDetector.export_onnx(..., imgsz=384, opset=17)` and verified against PyTorch CPU (`RFDETRDetector`) on 10 source-stratified `v6 test` images using the new 2-output DETR decoder in `scripts/detectors/onnx_adapter.py`:

| Metric | Value |
| --- | --- |
| **ONNX File / Size** | `experiments/exp_008_rfdetr_nano_v6/weights/exp_008_rfdetr_nano_v6.onnx` (`109.56 MB`, DVC-tracked) |
| **Input Tensor** | `input`: `[1, 3, 384, 384]` (`float32`, ImageNet-normalized RGB) |
| **Output Tensors** | `dets`: `[1, 300, 4]` (`cxcywh` normalized), `labels`: `[1, 300, 4]` (`3` classes + background logit) |
| **Parity @ `conf=0.25`** | `TP=156`, `FP=6`, `FN=4` → **`P=0.9630`**, **`R=0.9750`**, **`F1=0.9689`**, **`mean_iou=0.9885`** |
| **CPU Latency (10 imgs)** | PyTorch CPU: `44.31 ms/img` · ONNX Runtime CPU: `82.46 ms/img` |

---

## 5. Key Takeaways & Next Steps

1. **Remarkable `384×384` overall & recall strength:** `RFDETRNano` at `384×384` achieved **`0.684` overall `mAP50`**, **`0.598` litter recall**, **`0.520` small-litter recall** (`+6.8 pts` over `exp_007` at `960×960`, `+14.8 pts` over `exp_006` at `960×960`!), and dominated `compressed_480p` (`+5.9 pts` vs `exp_007`), `motion_blur` (`+6.6 pts`), and `combined_worst` (`+5.3 pts`).
2. **Important evaluation caveat (teacher-family alignment):** `exp_008` was trained on `v6`, whose missing `person`/`vehicle` labels on litter frames were auto-labeled by `RFDETRBase`, whereas `exp_006` and `exp_007` were trained on earlier splits with a different teacher family. Some of the `+14.3 pt` `Person AP50` gap reflects teacher-family alignment on `v6 test`; `Litter AP50` (100% human-annotated across all 7 sources) is the purest cross-family comparison (`exp_007: 0.585` > `exp_006: 0.554` > `exp_008: 0.540`).
3. **Why `exp_008` trails on `low_light_ir` litter and `Hard-Neg FPPI`:**
   - **No `edge_robust` pixel augmentations:** `exp_008` trained on clean/default transforms only, which explains why its `low_light_ir` litter AP50 dropped to `0.381` (vs `0.428` / `0.420` for `edge_robust`-trained models).
   - **Aggressive `conf=0.25` operating point:** RF-DETR's sigmoid scores yield high recall (`0.598`) alongside `0.632` hard-negative FPPI at `conf=0.25`; sweeping `eval_conf` to `0.35–0.50` is expected to trade a small recall drop for much lower FPPI.
4. **Edge footprint trade-off:** `exp_008` ONNX is `109.56 MB` (`fp32`) vs `10.06 MB` (`exp_006`) and `36.6 MB` (`exp_007`); FP16/INT8 quantization and pruning/distillation (or `ONNXSlim` + Jetson TensorRT FP16) are recommended before constrained edge deployment.
5. **Highest-ROI next experiments:**
   - Threshold sweep (`conf=0.30..0.55`) on `exp_008_rfdetr_nano_v6` to find the optimal live-tracking precision/recall/FPPI operating point.
   - Train `exp_009_rfdetr_nano_v6_robust` with `edge_robust` Albumentations pixel degradations (low-light, IR grayscale, motion blur, JPEG compression) to close the `low_light_ir` litter gap.
   - Test `exp_008_rfdetr_nano_v6` (`best.pth` and `.onnx`) directly in `scripts/live_litter_detector.py --source 0 --zoom-cascade --actor-classes person`.
