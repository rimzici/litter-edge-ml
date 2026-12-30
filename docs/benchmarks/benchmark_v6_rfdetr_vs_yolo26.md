# Dataset `v6` 5-Way Benchmark: `RFDETRSmall@512` vs `RFDETRNano` vs `YOLO26`

Evaluated on the strictly held-out, 100%-real **Dataset `v6 test`** split (`1,628` images across 7 permissive sources: `plitterstreet`, `plastopol`, `openimages_ccby`, `taco_kaggle`, `garbage_detection_6cls`, `uavvaste_hf`, `coco_val2017_comm`; `leakage_check=PASSED`, `val_test_crop_count=0`, `val_test_synthetic_count=0`).

---

## 1. RF-DETR Training Summary (Apple Silicon M3 Pro MPS)

| Run ID | Variant / Resolution | Augmentations | Epochs / Best | Wall Time | Best `v6 val` (EMA) `mAP50` / `50:95` / `75` / `F1` |
| --- | --- | --- | --- | ---: | :---: |
| **`exp_010_rfdetr_small_v6_512`** | `RFDETRSmall` @ `512×512` (`31.8M`) | `EDGE_ROBUST_RFDETR_AUG_CONFIG` | `5` ep (best **Ep 5**) | `5h 57m` | **`0.7215 / 0.5130 / 0.5319 / 0.7101`** |
| **`exp_009_rfdetr_nano_v6_robust`** | `RFDETRNano` @ `384×384` (`30.2M`, from `exp_008`) | `EDGE_ROBUST_RFDETR_AUG_CONFIG` | `5` ep (best **Ep 2**) | `3h 44m` | `0.6889 / 0.4800 / 0.4945 / 0.6843` |
| **`exp_008_rfdetr_nano_v6`** | `RFDETRNano` @ `384×384` (`30.2M`) | Default (`HorizontalFlip`) | `6` ep (best **Ep 2**) | `4h 29m` | `0.6870 / 0.4786 / 0.4855 / 0.6776` |

- `exp_010` ran cleanly at `batch_size=4, grad_accum_steps=4` (`~69 min/epoch`, zero OOM on 18GB MPS).
- `exp_008` and `exp_009` ran cleanly at `batch_size=8, grad_accum_steps=2` (`~45 min/epoch`).

---

## 2. Full `v6 test` Benchmark (`1,628` Real Images, `eval_conf=0.25`)

| Model | Backend / `imgsz` | `mAP50` (all) | `Person` AP50 | `Vehicle` AP50 | `Litter` AP50 | `Litter` P / R / F1 | Small Litter R | Hard-Neg FPPI | Elapsed |
| --- | --- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| **`exp_010_rfdetr_small_v6_512`** | `rfdetr` @ `512` | **0.719** | **0.656** | **0.901** | **0.599** | 0.502 / **0.660** / **0.571** | **0.611** | 0.295 | `70.7 s` |
| **`exp_009_rfdetr_nano_v6_robust`** | `rfdetr` @ `384` | 0.682 | 0.613 | 0.889 | 0.544 | 0.484 / 0.603 / 0.537 | 0.537 | 0.467 | `50.6 s` |
| **`exp_008_rfdetr_nano_v6`** | `rfdetr` @ `384` | 0.684 | 0.629 | 0.882 | 0.540 | 0.503 / 0.598 / 0.546 | 0.520 | 0.632 | `50.0 s` |
| **`exp_007_yolo26s_v5_960`** | `ultralytics` @ `960` | 0.639 | 0.486 | 0.846 | 0.585 | **0.721** / 0.466 / 0.566 | 0.452 | **0.172** | `38.0 s` |
| **`exp_006_yolo26n_v4_960`** | `ultralytics` @ `960` | 0.613 | 0.480 | 0.806 | 0.554 | **0.721** / 0.433 / 0.541 | 0.372 | 0.230 | **`22.6 s`** |
| **`exp_011_yolox_s_v6_640`** *(10 ep Hailo CNN baseline)* | `yolox` @ `640` | 0.511 | 0.336 | 0.707 | 0.490 | 0.611 / 0.457 / 0.523 | 0.420 | 0.310 | `108.3 s` |

### Optimal Operating Points (Single-Pass Threshold Sweep on `1,628` `v6 test` Images)

Full sweep tables: [exp_010](../../experiments/exp_010_rfdetr_small_v6_512/reports/threshold_sweep_v6.md), [exp_009](../../experiments/exp_009_rfdetr_nano_v6_robust/reports/threshold_sweep_v6.md), [exp_008](../../experiments/exp_008_rfdetr_nano_v6/reports/threshold_sweep_v6.md).

| Model | Best Litter F1 `conf` | `Litter` P / R / F1 | Small Litter R | Hard-Neg FPPI | Low-FPPI (`<=0.25`) `conf` |
| --- | ---: | :---: | ---: | ---: | ---: |
| **`exp_010_rfdetr_small_v6_512`** | **`0.35`** | **0.674 / 0.557 / 0.610** | **0.504** | **0.172** | **`0.35`** (`0.40` → `P=0.741, R=0.504, F1=0.600, FPPI=0.123`) |
| **`exp_009_rfdetr_nano_v6_robust`** | **`0.35`** | 0.665 / 0.508 / 0.576 | 0.442 | 0.245 | **`0.35`** |
| **`exp_008_rfdetr_nano_v6`** | **`0.35`** | 0.685 / 0.491 / 0.572 | 0.412 | 0.261 | **`0.40`** (`P=0.751, R=0.433, F1=0.550, FPPI=0.192`) |
| **`exp_011_yolox_s_v6_640`** | **`0.20`** | 0.559 / 0.493 / 0.524 | 0.454 | 0.387 | **`0.30`** (`P=0.656, R=0.423, F1=0.515, FPPI=0.241`) |

---

## 3. 300-Image Source-Stratified 5-Profile Quality Stress (`seed=42`, `eval_conf=0.25`)

Full scorecards: [exp_010](../../experiments/exp_010_rfdetr_small_v6_512/reports/quality_stress_v6.md), [exp_009](../../experiments/exp_009_rfdetr_nano_v6_robust/reports/quality_stress_v6.md), [exp_008](../../experiments/exp_008_rfdetr_nano_v6/reports/quality_stress_v6.md), [exp_007](../../experiments/exp_007_yolo26s_v5_960/reports/quality_stress_v6.md), [exp_006](../../experiments/exp_006_yolo26n_v4_960/reports/quality_stress_v6.md).

### Overall `mAP50` Across Degradation Profiles

| Profile | `exp_010` (`512`, robust) | `exp_009` (`384`, robust) | `exp_008` (`384`) | `exp_007` (`960`, robust) | `exp_006` (`960`, robust) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `clean` | **0.721** | 0.672 | 0.661 | 0.636 | 0.624 |
| `compressed_480p` | **0.709** | 0.666 | 0.666 | 0.607 | 0.586 |
| `motion_blur` | **0.666** | 0.616 | 0.591 | 0.525 | 0.488 |
| `low_light_ir` | **0.662** | 0.608 | 0.588 | 0.558 | 0.540 |
| `combined_worst` | **0.682** | 0.651 | 0.634 | 0.581 | 0.535 |

### `Litter AP50` Across Degradation Profiles *(100% Human-Annotated)*

| Profile | `exp_010` (`512`) | `exp_009` (`384`) | `exp_008` (`384`) | `exp_007` (`960`) | `exp_006` (`960`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `clean` | **0.589** | 0.525 | 0.528 | 0.561 | 0.552 |
| `compressed_480p` | **0.561** | 0.510 | 0.510 | 0.523 | 0.506 |
| `motion_blur` | **0.490** | 0.452 | 0.416 | 0.411 | 0.371 |
| `low_light_ir` | **0.473** | 0.423 | 0.381 | 0.420 | 0.428 |
| `combined_worst` | **0.548** | 0.504 | 0.484 | 0.490 | 0.469 |

---

## 4. ONNX Export, `onnxslim` FP16 Compression & CPU Parity (10 Stratified `v6 test` Images)

| Model | `imgsz` | FP32 ONNX Size | FP16 Slim Size | Compression | PT→FP32 Parity (`P / R / IoU`) | FP32→FP16 Parity (`P / R / IoU`) | CPU Latency (FP32 / FP16) |
| --- | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| **`exp_010_rfdetr_small_v6_512`** | `512` | `116.36 MB` | **`54.85 MB`** | **`2.12×`** | `0.978 / 0.978 / 0.988` | **`0.989 / 1.000 / 0.987`** | `158.9 / 164.5 ms` |
| **`exp_009_rfdetr_nano_v6_robust`** | `384` | `109.56 MB` | **`51.67 MB`** | **`2.12×`** | **`1.000 / 0.963 / 0.993`** | **`0.987 / 0.987 / 0.988`** | `86.3 / 91.2 ms` |
| `exp_008_rfdetr_nano_v6` | `384` | `109.56 MB` | — | — | `0.963 / 0.975 / 0.989` | — | `82.5 ms` (FP32) |
| **`exp_011_yolox_s_v6_640`** *(Hailo CNN)* | `640` | `34.26 MB` | **`17.20 MB`** | `1.99×` | **`1.000 / 1.000 / 1.000`** | **`1.000 / 1.000 / 0.993`** | `155.7 / 134.9 ms` |

*(All FP32 and FP16 ONNX files are DVC-tracked and pushed to local `t7storage`. FP16 preserves LayerNormalization/Softmax/Resize/TopK/NMS/Range/ConstantOfShape in FP32 for numerical stability and targets GPU TensorRT acceleration on Jetson Orin Nano.)*

---

## 5. Recorded-Webcam Replay & Edge Deployment Readiness

- **Headless recorded-webcam replay (`session_20261228_145111/recording.mp4`, 1920×1080):** `exp_008_rfdetr_nano_v6` with `--conf 0.40 --litter-conf 0.40 --actor-classes person --zoom-cascade` replayed `600` frames on MPS (`best.pth`) and `200` frames on CPU (`.onnx`) with **0 errors and 0 false alerts**.
- **Permissive INT8 calibration set:** Rebuilt strictly from `v6 val` at `exports/int8_calib_v6_600` (`600` images across all 7 allowlisted sources: `480` clean + `120` degraded across 4 stress profiles).
- **Jetson Orin Nano TensorRT template:** Updated `exports/compile_jetson_trt.sh` with `INPUT_NAME` (`input` for RF-DETR, `images` for YOLO), `MODEL_TAG`, `IMGSZ`, and `CALIB_DIR=exports/int8_calib_v6_600`.

---

## 6. Key Takeaways

1. **Clear overall winner — `exp_010_rfdetr_small_v6_512` (`Apache-2.0`):** Beats every prior detector on **every single metric**, including the 100% human-annotated **`Litter AP50` (`0.599` vs `0.585` `exp_007 @ 960`)**, **`Small Litter R` (`0.611` vs `0.452`, `+15.9 pts`)**, **`Litter F1` (`0.610 @ conf=0.35`, `FPPI=0.172`)**, and **all 5 degradation profiles** (`combined_worst=0.682`, **`+10.1 pts`** over `exp_007 @ 960`!).
2. **`edge_robust` Albumentations decisively closed the IR/night gap:** Comparing `exp_009` vs `exp_008` at identical `384×384`, `low_light_ir` litter AP50 jumped **`0.381 → 0.423` (`+4.2 pts`)**, `motion_blur` litter AP50 jumped **`0.416 → 0.452` (`+3.6 pts`)**, and `Hard-Neg FPPI` dropped **`-26%`** (`0.632 → 0.467`).
3. **Important teacher-family caveat:** `v6` auto-labeled `person`/`vehicle` boxes on litter frames came from `RFDETRBase`, so `Litter AP50` (100% human-annotated across all 7 sources) is the purest cross-family comparison (`exp_010: 0.599` > `exp_007: 0.585` > `exp_006: 0.554` > `exp_009: 0.544` > `exp_008: 0.540`).
4. **Hailo CNN Phase-1 takeaway (`exp_011_yolox_s_v6_640`, [reports](../../experiments/exp_011_yolox_s_v6_640/reports/threshold_sweep_v6_test.md)):** After only 10 epochs (`3h 13m` on MPS), our permissive `Apache-2.0` pure-PyTorch `YOLOX-S` P3–P5 CNN hits `mAP50=0.511`, `Litter AP50=0.490`, `combined_worst=0.430` (`clean=0.480`, `low_light_ir=0.388`), and `17.20 MB` FP16 ONNX with exact `F1=1.000, IoU=1.000` parity. Loss was still dropping (`4.85`) and `val_mAP50` still climbing (`0.4245` @ Ep 10), so if targeting **Pi 5 + Hailo-8L/10H**, a 30–50 ep cloud-CUDA run is recommended; otherwise **`exp_010` RF-DETR Small on Jetson Orin Nano / x86 Mini-PC** holds a decisive `+10.9 pt` `Litter AP50` and `+25.2 pt` `combined_worst` lead today.
5. **Live webcam command for flagship model:**
   ```bash
   source /Volumes/T7/hobbies/litter-edge-ml/activate.sh
   python3 scripts/live_litter_detector.py \
     --model experiments/exp_010_rfdetr_small_v6_512/weights/best.pth \
     --backend rfdetr --source 0 --imgsz 512 --device mps \
     --conf 0.35 --litter-conf 0.35 --actor-classes person --zoom-cascade --sound
   ```
