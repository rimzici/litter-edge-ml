# Edge Litter Detection v2 — Asymmetric Distillation & 3-Stage Pipeline Plan

## 1. Objectives & Constraints
- **Primary Goal:** Detect all possible varieties of street litter (including minute wrappers, cups, paper, bags, irregular debris) dropped by any `person` or `vehicle` across all camera angles, lighting conditions (day, dusk, night IR, headlight glare), and climates (rain, wet roads, fog).
- **Secondary Goal:** Run 100% locally on the cheapest, most flexible, and scalable edge setup (target: **Raspberry Pi 5 8GB + AI HAT+ 2 [Hailo-10H]**), with an indoor/outdoor split (only PoE IP camera + 12V DC night LED outdoors).
- **Data Constraint:** Cannot manually film/collect all litter varieties, vehicles, angles, and weather conditions. Must rely on public datasets, procedural synthesis, and automated hard-negative mining.

---

## 2. Model Architecture Strategy (Heavy Offline Teachers -> Tiny Edge Student)
Instead of deploying a heavy foundation model (DINOv3 / RF-DETR) on the edge, keep heavy intelligence offline during training and deploy a razor-thin, 100% CNN detector on the NPU:

| Role | Model | Where It Runs | Purpose |
| :--- | :--- | :--- | :--- |
| **Visual Foundation Teacher** | **DINOv3** (`dinov3/vitb16` or `dinov3/vitl16`) | Offline (Linux/Cloud GPU) | Transfers dense texture & irregular-shape representations to the tiny student via self-supervised distillation (`LightlyTrain`). |
| **Task / Pseudo-Label Teacher** | **RF-DETR Small** (or GroundingDINO) | Offline (Mac / Cloud GPU) | Auto-labels `0: person`, `1: vehicle`, `2: litter` on unlabeled street footage and filters synthetic outputs. |
| **Edge Student (Stage 2)** | **YOLOv8n** or **YOLO11n** (3 classes, optional P2 stride-4 head) | **On-Device (Pi 5 + Hailo-10H)** | 100% CNN, compiles cleanly to Hailo INT8 `.hef`, preserves 96–100% mAP, portable to any low-cost NPU/GPU. |
| **Confirmation Judge (Stage 3)** | **2B–3B INT4 VLM** (`hailo-ollama`) | **On-Device (Hailo-10H)** | Evaluates tightly cropped 2×2 storyboards (`T1–T4`) to reject false positives and handle edge cases. |

---

## 3. Automated 4-Pillar Data Engine (Zero Manual Filming)
1. **Real-World Anchor Datasets:** Merge public street/aerial datasets (**TACO**, **pLitter**, **DataCluster India**, **UAVVaste**) remapped to `0: person`, `1: vehicle`, `2: litter`.
2. **Copy-Paste Synthesis for Minute Litter:**
   - Use **SAM 2** offline to extract pixel-accurate masks of diverse trash items from close-up datasets.
   - Programmatically paste cutouts onto clean Indian/global street backgrounds (e.g., IDD, BDD100K, street-walk frames) scaled down to **10×10–40×40 px** with Poisson blending, subtle drop shadows, and motion blur.
3. **Climate, Lighting & Camera Domain Randomization:**
   - Apply physics-based augmentations (**Albumentations** / **Automold**): rain streaks, wet-road specular glare, fog, harsh shadows, monochrome Night IR noise, headlight flares, perspective warp (2.5m–6m pole angles), and H.264/JPEG compression artifacts.
4. **Hard-Negative Mining:**
   - Include 15–20% clean background images (fallen leaves, puddles, shadows, pedestrians with bags) with empty `.txt` labels to suppress false positives.

---

## 4. 3-Step Training & Quantization Recipe
1. **Step 1 — DINOv3 Distillation (`LightlyTrain`):** Distill `dinov3/vitb16` (or `vitl16`) into `YOLOv8n` / `YOLO11n` using unlabeled street frames + synthetic backgrounds. *(Note: `LightlyTrain` requires Linux CUDA for GPU acceleration; macOS is CPU-only.)*
2. **Step 2 — Supervised Fine-Tuning:** Fine-tune the distilled checkpoint on the unified 3-class real + synthetic + hard-negative dataset (strictly split by source/session to prevent leakage). Benchmark against `RF-DETR Small` (`mAP50 = 0.719`).
3. **Step 3 — INT8 Calibration & Export:** Compile to Hailo-10H `.hef` on x86-64 Linux using **1,024+ representative calibration images** spanning day, night IR, rain, and minute litter.

---

## 5. Runtime 3-Stage Edge Pipeline (100% Local on Pi 5 + Hailo-10H)
- **Stage 1 (Motion + ROI Gate — Pi CPU):** 1–2 FPS frame-differencing inside user-drawn road/sidewalk ROI. Keeps Pi cool when street is empty.
- **Stage 2 (High-Recall Detector + ByteTrack — Hailo-10H):** Runs distilled CNN at 5–10 FPS with a lower `litter` threshold (`0.30–0.35`) to maximize recall on minute trash. Triggers 12V night LED via GPIO on `person`/`vehicle`, and flags `LITTER_DROPPED` in 1.5–2s.
- **Stage 3 (High-Precision VLM Gate — Hailo-10H):** Wakes asynchronously on Stage-2 triggers, inspects a tightly cropped **2×2 storyboard** (`T1: before`, `T2: drop`, `T3: stationary`, `T4: departure`), and outputs strict JSON (`is_littering: true/false`).
- **Self-Improving Loop:** Any Stage-3 rejection is auto-saved to `hard_negatives/` on the USB 3.0 SSD for periodic retraining.
