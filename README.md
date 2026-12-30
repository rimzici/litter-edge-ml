# `litter-edge-ml`

Lightweight 3-class edge object detection (`0: person`, `1: vehicle`, `2: litter`) paired with a **ByteTrack + instant drop-triggered two-tier alerting pipeline**:

- **Tier 1 — `TIER1_LITTER_DROPPED` (~1.5s):** Fires when a new non-static litter item stays stationary near a recent person or vehicle outside the carried-body zone.
- **Tier 2a — `TIER2A_CONFIRMED_ABANDONED` (~5s):** Confirms the dropped item remained unattended.
- **Tier 2b — `TIER2B_CANCELLED_PICKED_UP`:** Automatically cancels the alert if a person returns and picks the item up.

**Deployment targets:** Raspberry Pi 5 + Hailo AI HAT+, NVIDIA Jetson Orin Nano, and live MacBook / external webcam testing on Apple Silicon (`device=mps`).

---

## System Pipeline

```mermaid
flowchart LR
    Cam["Camera / Video Feed"] --> Det["Model-Agnostic Detector (RF-DETR / ONNX / YOLO26)"]
    Det --> Zoom["Optional --zoom-cascade (Actor Lower-Body Crops)"]
    Zoom --> Trk["ByteTrack + Spatial ID Continuity"]
    Trk --> Filter["Warmup Static Baseline & Carried-Item Guard"]
    Filter --> T1["TIER1_LITTER_DROPPED (~1.5s)"]
    T1 --> T2A["TIER2A_CONFIRMED_ABANDONED (~5s)"]
    T1 --> T2B["TIER2B_CANCELLED_PICKED_UP"]
```

---

## Model Benchmarks

### 1. Permissive Dataset `v6 test` (`1,628` Real Images, `eval_conf=0.25`)

Full 5-way comparison: [benchmarks/benchmark_v6_rfdetr_vs_yolo26.md](docs/benchmarks/benchmark_v6_rfdetr_vs_yolo26.md) · Model/Hardware matrix: [MODEL_REGISTRY.md](docs/MODEL_REGISTRY.md) · Stress scorecards: [exp_010](experiments/exp_010_rfdetr_small_v6_512/reports/quality_stress_v6.md), [exp_009](experiments/exp_009_rfdetr_nano_v6_robust/reports/quality_stress_v6.md), [exp_008](experiments/exp_008_rfdetr_nano_v6/reports/quality_stress_v6.md), [exp_007](experiments/exp_007_yolo26s_v5_960/reports/quality_stress_v6.md), [exp_006](experiments/exp_006_yolo26n_v4_960/reports/quality_stress_v6.md) · Sweeps: [exp_010](experiments/exp_010_rfdetr_small_v6_512/reports/threshold_sweep_v6.md), [exp_009](experiments/exp_009_rfdetr_nano_v6_robust/reports/threshold_sweep_v6.md), [exp_008](experiments/exp_008_rfdetr_nano_v6/reports/threshold_sweep_v6.md).

| Model | Backend / `imgsz` | `mAP50` (all) | `person` AP50 | `vehicle` AP50 | `litter` AP50 | `litter` F1 @ opt `conf` | Small Litter R | Stress (`clean` → `worst`) | ONNX FP32 → FP16 |
| --- | --- | ---: | ---: | ---: | ---: | :---: | ---: | :---: | --- |
| **`exp_010_rfdetr_small_v6_512`** *(Flagship, `Apache-2.0`)* | `rfdetr` @ `512` | **0.719** | **0.656** | **0.901** | **0.599** | **0.610** @ `0.35` *(FPPI `0.172`)* | **0.611** | **0.721 → 0.682** | `116.4` → **`54.9 MB`** (`IoU=0.987`) |
| **`exp_009_rfdetr_nano_v6_robust`** *(Compact, `Apache-2.0`)* | `rfdetr` @ `384` | 0.682 | 0.613 | 0.889 | 0.544 | 0.576 @ `0.35` *(FPPI `0.245`)* | 0.537 | 0.672 → 0.651 | `109.6` → **`51.7 MB`** (`IoU=0.988`) |
| `exp_008_rfdetr_nano_v6` (`Apache-2.0`) | `rfdetr` @ `384` | 0.684 | 0.629 | 0.882 | 0.540 | 0.572 @ `0.35` *(FPPI `0.261`)* | 0.520 | 0.661 → 0.634 | `109.6 MB` (`IoU=0.989`) |
| `exp_007_yolo26s_v5_960` | `ultralytics` @ `960` | 0.639 | 0.486 | 0.846 | 0.585 | 0.566 @ `0.25` *(FPPI **`0.172`**)* | 0.452 | 0.636 → 0.581 | `36.6 MB` (`IoU=0.979`) |
| `exp_006_yolo26n_v4_960` | `ultralytics` @ `960` | 0.613 | 0.480 | 0.806 | 0.554 | 0.541 @ `0.25` *(FPPI `0.230`)* | 0.372 | 0.624 → 0.535 | **`10.1 MB`** (`IoU=0.957`) |

*(Note: `exp_008`–`exp_010` trained on `v6` with `RFDETRBase` teacher actor labels; `Litter AP50` is 100% human-annotated across all 7 sources. See the benchmark report for full `0.25` and swept operating-point breakdowns.)*

### 2. Earlier `v5 test` Reference Baselines (`1,900` Images)

| Model | Eval Size | `all` mAP50 / 50-95 | `person` mAP50 | `vehicle` mAP50 | `litter` mAP50 / 50-95 | Stress (`clean` → `worst`) | MPS Infer |
| --- | ---: | :---: | ---: | ---: | :---: | :---: | ---: |
| `exp_007_yolo26s_v5_960` *(Stage-2)* | `960` | **0.552 / 0.311** | **0.439** | **0.654** | 0.564 / 0.308 | **0.576** → 0.473 | `1.9 ms` |
| `exp_006_yolo26n_v4_960` | `960` | 0.541 / 0.296 | 0.403 | 0.622 | **0.599 / 0.319** | 0.573 → **0.484** | `2.1 ms` |
| `exp_007a_yolo26s_v5_640` | `640` | 0.506 / 0.275 | 0.365 | 0.590 | 0.563 / 0.300 | 0.524 → 0.443 | **`1.2 ms`** |

- Detailed reports: [benchmark_v6_rfdetr_vs_yolo26.md](docs/benchmarks/benchmark_v6_rfdetr_vs_yolo26.md), [dataset_v6_report.md](docs/benchmarks/dataset_v6_report.md), [MODEL_REGISTRY.md](docs/MODEL_REGISTRY.md), [legacy archive](docs/archive/).

---

## Key Iterations, Crucial Issues Detected & Improvements

| Area | Issue Detected | Root Cause | Fix & Measured Impact |
| --- | --- | --- | --- |
| **Leakage-Proof Data** | Duplicate Roboflow/VOC exports & adjacent-frame leakage | Same images re-encoded across archives and video sequences | Source/clip prefix + MD5/SHA-256 + `dhash` clustering; 100%-real `val`/`test`; **`leakage_check=PASSED`** (`v6`: `21,057` total images, `8,764` groups) |
| **Catastrophic Forgetting** | Litter-only fine-tuning erases `person`/`vehicle` | Trash datasets omit people/vehicles | Always keep 3 classes; auto-label missing actors using cached teacher detectors (`RFDETRBase` on `v6`) + hard-negative street frames |
| **Small-Object Gap** | Distant litter & elevated actors collapsed at `640px` (`AP_small=0.114`) | High-res street/pole photos downsampled `4–6×`, shrinking wrappers below stride visibility | Higher input resolution (`+44%` rel `AP_small`), train-only native `960×960` crops (`5,009` in `v6`), and overlapping tiled inference (`predict_tiled.py`, `+23.5 pts` small recall) |
| **Camera Degradation** | `-33` to `-36 pts` `mAP50` collapse on low-light/IR & blur | Training on clean photos only left detectors fragile to compression, motion blur, night noise, and IR grayscale | Added online `edge_robust` preset (`albumentations==2.0.8`, 10 pixel-only transforms) → `+8.2 pts` low-light `mAP50`, `+7.1 pts` compressed, `-61%` to `-87%` FPPI |
| **18GB MPS Swap Thrashing** | `yolo26s @ 960px, batch=8` hit `13.4G` MPS & thrashed swap | Unified memory spilled to SSD swap | Switch to `--batch 4 --workers 2` → `6.4–7.4G` MPS (`~4–5×` faster) |
| **Live Webcam Edge Cases** | Static background false positives; tiny dropped items flickered; held-in-hand & seated-lap items fired Tier 1 | Warmup didn't suppress static `vehicle` boxes; ByteTrack ID resets zeroed timers; motion-only suppression missed stationary held items & bottom-cropped seated frames | Added warmup static-vehicle filter, `--actor-classes person`, spatial track-ID continuity, `--zoom-cascade`, upper-body (`78%`) + bottom-cropped (`100%`) carried-item guard (`274` tests passing) |

---

## Dataset `v6` Overview

Built with [scripts/build_dataset_v6.py](scripts/build_dataset_v6.py) (`leakage_check=PASSED`, `val_test_crop_count=0`, `val_test_synthetic_count=0`) and DVC-tracked at `data/datasets/v6.dvc` (with zero-copy Roboflow/COCO symlink layout exported to `data/datasets/v6_coco/`):

| Split | Total Imgs | Real Imgs | `person` Boxes | `vehicle` Boxes | `litter` Boxes | Empty BG |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `train` | 18,193 | 10,384 | 6,099 | 4,858 | 80,142 | 325 |
| `val` | 1,236 | 1,236 | 430 | 302 | 7,282 | 40 |
| `test` | 1,628 | 1,628 | 449 | 517 | 9,712 | 40 |

Surviving real sources (`13,248` images): `plitterstreet` (`4,986`), `plastopol` (`2,399`), `openimages_ccby` (`1,981`), `taco_kaggle` (`1,492`), `garbage_detection_6cls` (`982`), `uavvaste_hf` (`772`), and `coco_val2017_comm` (`636`). Missing `person`/`vehicle` annotations on litter frames are auto-labeled via cached `RFDETRBase` (`Apache-2.0`, `data/cache/teacher_rfdetr/`).

---

## Prerequisites & Setup

### Requirements
- **macOS (Apple Silicon M1/M2/M3 Pro+, 16–18GB+ unified memory recommended)** with Xcode Command Line Tools (`xcode-select --install`) and [Homebrew](https://brew.sh/).
- **Python 3.12** (installed via Homebrew: `brew install python@3.12`).
- **External SSD** (optional; this workspace uses `/Volumes/T7/hobbies/` so caches, raw data, and weights stay off the internal drive).
- **macOS Camera Permission** granted to your terminal app (**System Settings → Privacy & Security → Camera**) for live webcam testing.

### Step-by-Step Installation
```bash
# 1. Install Python 3.12 (if not already installed)
brew install python@3.12

# 2. Clone or navigate to the workspace
cd /Volumes/T7/hobbies/litter-edge-ml

# 3. Create virtual environment with Python 3.12
/opt/homebrew/opt/python@3.12/bin/python3.12 -m venv .venv

# 4. Activate environment (sets PIP_CACHE_DIR, TORCH_HOME, YOLO_CONFIG_DIR, HF_HOME, RF_HOME, XDG_CACHE_HOME on T7)
source /Volumes/T7/hobbies/litter-edge-ml/activate.sh

# 5. Install pinned dependencies (keep albumentations==2.0.8 for MIT license)
pip install --upgrade pip
pip install torch torchvision "rfdetr[train]" ultralytics "albumentations==2.0.8" \
  pycocotools onnx onnxslim onnxruntime lap dvc pytest opencv-python pillow

# 6. Verify Apple Silicon MPS acceleration
python3 -c "import torch; print('MPS available:', torch.backends.mps.is_available())"

# 7. Run the full unit test suite (expects 288 passed)
pytest -q tests/
```

> **Note:** Always run `source /Volumes/T7/hobbies/litter-edge-ml/activate.sh` at the start of each shell session so all caches stay on `/Volumes/T7/hobbies/.ml_cache/`.

### Restore DVC-Tracked Assets (Local Remote)
```bash
source /Volumes/T7/hobbies/litter-edge-ml/activate.sh
dvc status -c data/datasets/v6.dvc
# If pulling datasets/weights from local remote t7storage (/Volumes/T7/hobbies/litter-edge-ml/.dvc_storage):
# dvc pull data/datasets/v6.dvc
```

---

## Usage Guide

### 1. Run Unit Tests
```bash
source /Volumes/T7/hobbies/litter-edge-ml/activate.sh
pytest -q tests/
```

### 2. Build Dataset `v6`
```bash
# Download permissive Open Images V7 person/vehicle/BG subset
python3 scripts/download_openimages_pv.py --help

# Build Dataset v6 (cached RFDETRBase teacher, native 960x960 crops, synthetics, leakage check)
caffeinate -dims python3 scripts/build_dataset_v6.py --help

# Export zero-copy Roboflow/COCO symlink layout for COCO-native trainers
python3 scripts/export_dataset_coco.py \
  --data configs/dataset_v6.yaml \
  --out-dir data/datasets/v6_coco \
  --layout roboflow
```

### 3. Train (Model-Agnostic & Quality-Aug Runners)
Always validate arguments with `--dry-run` first, pass an absolute `--project` path, and wrap long runs in `caffeinate -dims`:

```bash
# RF-DETR Nano (Apache-2.0) via unified plugin trainer
python3 scripts/train_detector.py \
  --backend rfdetr --model rfdetr-nano \
  --data /Volumes/T7/hobbies/litter-edge-ml/configs/dataset_v6.yaml \
  --project /Volumes/T7/hobbies/litter-edge-ml/experiments \
  --name exp_008_rfdetr_nano_v6 --dry-run

# Quality-augmented YOLO-style training with Albumentations edge_robust preset
python3 scripts/train_with_quality_aug.py \
  --model path/to/weights.pt \
  --data /Volumes/T7/hobbies/litter-edge-ml/configs/dataset_v6.yaml \
  --project /Volumes/T7/hobbies/litter-edge-ml/experiments \
  --name exp_custom_960 \
  --aug-preset edge_robust \
  --epochs 8 --patience 4 --imgsz 960 --batch 4 --workers 2 \
  --device mps --optimizer AdamW --lr0 0.0002 --lrf 0.01 \
  --dry-run
```

### 4. Evaluate, Stress-Test & Predict
```bash
# 5-profile source-stratified quality-stress benchmark (works with any backend / .onnx)
python3 scripts/eval_quality_stress.py \
  --model path/to/model_or_checkpoint \
  --data configs/dataset_v6.yaml --split test --max-images 300 \
  --out-md docs/quality_stress_custom.md

# Compare architecture & weight drift between two checkpoints
python3 scripts/compare_models.py --help

# High-resolution tiled small-object inference on a single photo
python3 scripts/predict_tiled.py \
  --model path/to/model.onnx \
  --source path/to/photo.jpg --grid 4x4 --imgsz 640 --conf 0.35 --device mps
```

### 5. Live Webcam / Video Testing
```bash
# List available camera indices
python3 scripts/live_litter_detector.py --list-cameras

# Indoor / workspace test with flagship exp_010 (person-only actors + zoom-cascade + tuned conf=0.35)
python3 scripts/live_litter_detector.py \
  --model experiments/exp_010_rfdetr_small_v6_512/weights/best.pth \
  --backend rfdetr --source 0 --imgsz 512 --device mps \
  --conf 0.35 --litter-conf 0.35 --sound --zoom-cascade --actor-classes person

# Outdoor / street CCTV test (tracks both person and vehicle, with optional ROI polygon)
python3 scripts/live_litter_detector.py \
  --model path/to/model.onnx \
  --source path/to/cctv.mp4 --imgsz 960 --device mps --zoom-cascade --actor-classes all
  # add: --roi-json path/to/roi.json
```

**Interactive Window Hotkeys:** `q` / `Esc` quit · `b` recalibrate background warmup · `r` reset active alerts · `s` manual snapshot.

Recordings (`recording.mp4`), alert snapshots (`alert_*.jpg`), and structured logs (`events.jsonl`) are saved automatically under `experiments/live_recordings/session_YYYYMMDD_HHMMSS/`.

### 6. Edge Export, Parity Verification & Hardware Compilation
```bash
# Verify ONNX vs PyTorch numerical parity
python3 scripts/verify_onnx_parity.py \
  --pt path/to/best.pt \
  --onnx path/to/best.onnx \
  --data configs/dataset_v6.yaml --split test --imgsz 960

# Generate source-stratified INT8 calibration set (already built at exports/int8_calib_v6_600)
python3 scripts/prepare_edge_calibration.py --help

# Compile on target edge host
bash exports/compile_hailo_hef.sh exports/best.onnx   # Raspberry Pi 5 + Hailo AI HAT+
bash exports/compile_jetson_trt.sh exports/best.onnx  # NVIDIA Jetson Orin Nano
```

---

## Adding a New Edge Model (Plug-and-Play Architecture)

All evaluation, stress-testing, tiled prediction, ONNX parity, and live ByteTrack scripts talk to a model-agnostic `BaseDetector` interface in [scripts/detectors/](scripts/detectors/) — so dropping in a new detector family (e.g., **RF-DETR**, **D-FINE**, **RT-DETRv2**, **YOLOX**, or any **`.onnx`** export) requires **zero changes** to downstream pipelines.

### 3-Step Drop-In Workflow
1. **Create an adapter** in `scripts/detectors/<name>_adapter.py` subclassing `BaseDetector` and decorated with `@register_detector("<name>")` (implement `predict_batch`, plus optional `train`, `track_frame`, and `export_onnx`). Import it in [scripts/detectors/\_\_init\_\_.py](scripts/detectors/__init__.py).
   - Built-in backends: **`rfdetr`** (`Apache-2.0`, auto-reads `training_config.json`), **`onnx`** (auto-handles YOLO `(1, 4+nc, A)`, end-to-end `(1, N, 6)`, and 2-output DETR `(dets, labels)` heads), and **`ultralytics`**.
2. **(Optional) Export dataset to COCO with zero-copy symlinks** for COCO-native trainers:
   ```bash
   python3 scripts/export_dataset_coco.py \
     --data configs/dataset_v6.yaml \
     --out-dir data/datasets/v6_coco \
     --layout roboflow   # or 'coco' for standard instances_{split}.json
   ```
3. **Train, evaluate, tile-predict, and run live webcam** using `--backend <name>` (or omit `--backend` for auto-detection from `.onnx` / `rfdetr-*` / `.pt`):
   ```bash
   python3 scripts/train_detector.py --backend rfdetr --model rfdetr-nano --data configs/dataset_v6.yaml --name exp_008_rfdetr_nano_v6 --dry-run
   python3 scripts/eval_quality_stress.py --model path/to/model.onnx --data configs/dataset_v6.yaml --split test --max-images 300
   python3 scripts/predict_tiled.py --model path/to/model.onnx --source path/to/photo.jpg --grid 3x3
   python3 scripts/live_litter_detector.py --model path/to/model.onnx --source 0 --zoom-cascade
   ```

---

## Repository Structure

```text
litter-edge-ml/
├── activate.sh                    # Activates .venv and pins all ML caches to /Volumes/T7/hobbies/.ml_cache
├── AGENTS.md / CLAUDE.md          # Agent rules, hardware guidance, and licensing guidelines
├── README.md                      # This guide
├── configs/                       # dataset_v6.yaml, models.yaml, hardware/*.yaml
├── plans/                         # Active architecture plan (v2.1) & reviews/
├── docs/                          # PLAN.md, JOURNAL.md, MODEL_REGISTRY.md, benchmarks/, archive/, journal/
├── scripts/                       # Modular, typed data/training/eval/live/export scripts
│   ├── detectors/                 # BaseDetector plugin registry + YAML profile loader
│   ├── repo_hygiene.py            # Automated anti-bloat, docs, and registry checker
│   ├── download_openimages_pv.py  # Permissive Open Images V7 person/vehicle/BG downloader
│   ├── build_dataset_v6.py        # Leakage-proof Dataset v6 builder (RFDETRBase teacher)
│   ├── export_dataset_coco.py     # Zero-copy YOLO -> COCO/Roboflow symlink exporter
│   ├── generate_synthetic_litter.py # Train-only contextual littering & weather composites
│   ├── train_detector.py          # Unified model-agnostic training CLI
│   ├── train_with_quality_aug.py  # Albumentations edge_robust training wrapper
│   ├── eval_quality_stress.py     # 5-profile camera-degradation stress evaluator
│   ├── eval_inference_tuning.py   # Multi-scale, TTA, and tiled inference benchmark
│   ├── predict_tiled.py           # Overlapping tiled inference CLI for high-res photos
│   ├── live_litter_detector.py    # Live camera/video ByteTrack two-tier alerting pipeline
│   ├── compare_models.py          # Weight drift & architecture diff utility
│   ├── prepare_edge_calibration.py # Stratified INT8 calibration builder & compile scripts
│   ├── verify_onnx_parity.py      # PyTorch vs ONNX Runtime parity checker
│   └── download_resumable.py      # Chunked HTTP Range downloader with MD5 verification
├── tests/                         # pytest suite (288 unit & smoke tests)
├── exports/                       # int8_calib_v6_600 / int8_calib_v6_1024 + Hailo/Jetson compile templates
├── edge_runtime/                  # Composable v2.1 edge daemon, RTSP grabber, ring buffer, LED, Stage-3 VLM & FastAPI Web UI
├── experiments/                   # Gitignored heavy weights (.pt/.pth/.onnx via DVC) + tracked summary plots/metrics
├── models/                        # Base pretrained checkpoints (gitignored)
└── data/                          # Permissive raw/processed datasets & DVC pointer (v6.dvc)
```

---

## Credits & Licensing

### A. Datasets (Dataset `v6`)

| Dataset | License | Citation / Source |
| --- | --- | --- |
| **pLitterStreet** | **CC BY 4.0** | Sriram Reddy Mandhati, Lakmal Deshapriya, Chatura Lavanga Mendis, Kavinda Gunasekara, Frank Yrle, & Angsana Chaksan (2022). *pLitterStreet - Street Level Plastic Litter Detection Dataset* (v1.0.0). Zenodo. https://doi.org/10.5281/zenodo.8288500 |
| **PlastOPol** | **CC BY 4.0** | *PlastOPol Dataset* (underlying imagery via Marine Debris Tracker). Zenodo. https://doi.org/10.5281/zenodo.5829155 |
| **TACO** (*Trash Annotations in Context*) | **CC BY 4.0** | Pedro F. Proença & Pedro Simões (2020). https://tacodataset.org/ |
| **UAVVaste** | **Apache-2.0** (upstream) / CC BY 4.0 | PUTvision. https://github.com/PUTvision/UAVVaste |
| **Garbage Classification (6-cls)** | **CC BY 4.0** | Roboflow Universe (`material-identification/garbage-classification-3`, v2). |
| **Open Images V7** *(filtered subset)* | **CC BY 4.0** (annotations) / **CC BY 2.0 & Public Domain** (images) | Kuznetsova et al., Google Open Images V7 validation subset. |
| **COCO 2017** *(filtered subset)* | **CC BY 4.0** (annotations) / **CC BY 2.0 & Public Domain** (images) | Lin et al. (2014). Filtered strictly to license IDs `4`, `7`, and `8`. |

### B. Frameworks & Libraries

| Library | License | Notes |
| --- | --- | --- |
| **RF-DETR (`rfdetr`)** | **Apache-2.0** | Primary permissive edge transformer detector & teacher auto-labeler. |
| **YOLOX** *(pure-PyTorch port + Megvii COCO weights)* | **Apache-2.0** | Hailo-track 100% CNN detector (`P3–P5`, RGB `[0, 1]` folded stem). |
| **Albumentations `2.0.8`** | **MIT** | Pinned at `2.0.8` for pixel-only `edge_robust` degradations. |
| **FastAPI** / **Uvicorn** / **`httpx`** / **`python-multipart`** | **MIT** / **BSD-3** / **BSD-3** / **Apache-2.0** | Local edge runtime Web UI (`:8000`) & async Stage-3 VLM HTTP clients. |
| **PyTorch & TorchVision** | **BSD-3-Clause** | Training and Apple Silicon MPS backend. |
| **OpenCV (`opencv-python`)** | **Apache-2.0** | Video I/O, HUD rendering, image transforms. |
| **ONNX / ONNX Runtime / ONNXSlim** | **Apache-2.0 / MIT** | Edge model export, simplification, and parity verification. |
| **ByteTrack** | **MIT** | Multi-object tracking association. |
| **`lap` / `pycocotools`** | **BSD-2-Clause** | Linear assignment for tracking & COCO size-stratified evaluation. |
| **DVC** | **Apache-2.0** | Local heavy-asset tracking (`t7storage`). |
| **Pillow** / **`pytest`** | **HPND** / **MIT** | Image handling and unit testing. |
