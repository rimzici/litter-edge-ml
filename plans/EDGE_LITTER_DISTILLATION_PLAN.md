# Edge Litter Detection v2.1 — Validated Architecture & Execution Plan

**Status:** Revised v2.1 (Post-Independent Review)
**License Policy:** Permissive (`Apache-2.0` / `MIT`) for all production runtime & training code (avoiding `AGPL-3.0` lock-in and restrictive or unverified datasets).

---

## 1. Objectives & Constraints

* **Primary Goal:** High-recall, low-false-positive detection of all street litter varieties (including minute wrappers, cups, paper, bags, and unseen irregular debris) dropped by any `person` or `vehicle` across varying angles, lighting (day, dusk, night IR, headlight glare), and climates (rain, wet roads, fog).
* **Secondary Goal:** Run 100% locally (or with optional `<₹10/mo` cloud Stage-3 fallback) on the cheapest, most scalable indoor edge setup, using an **indoor/outdoor split** (only IP67 PoE camera + 12V/24V DC night LED outdoors).
* **Data Constraint:** Rely on public permissive datasets (`v6`, 18.2k labeled images), controlled procedural synthesis, and human-verified hard-negative mining rather than massive manual filming.

---

## 2. What Changed from v2.0 (Validated Cuts & Fixes)

| Removed / Changed | Why (Validated Across Both Independent Reviews) |
| :--- | :--- |
| **Cut DINOv3 + `LightlyTrain` SSL** | `v6` already has 18.2k labeled images + a strong `Apache-2.0` teacher (`exp_010_rfdetr_small_v6_512`, `mAP50=0.719`). Distilling ViT into a ~3M CNN needs 100–300 epochs on Linux CUDA for minimal gain, and `LightlyTrain` is `AGPL-3.0`. |
| **Cut P2 (stride-4) Head** | Quadruples anchors (`160×160`), breaks stock Hailo NMS configs, and degrades under INT8 PTQ. Replaced by **actor-anchored `--zoom-cascade`** + better optics. |
| **Cut Stage 1 Motion Gate** | Mains-powered indoor compute saves only ~1–2W while creating a 1–3s blind zone that misses 40 km/h vehicle tosses and breaks `T1: before` pre-roll. Replaced by **continuous 5–10 FPS inference + 5–10s RAM ring buffer**. |
| **Cut `hailo-ollama` for VLMs** | `hailo-ollama` is text-LLM only; Hailo VLMs (`Qwen2-VL-2B`) run via Hailo's Python/C++ VLM API at **`336×336`**, where a naive 2×2 grid shrinks tiny wrappers to 3–6 px smudges. |
| **Cut Auto-Ingested `hard_negatives/`** | Auto-saving VLM rejections poisons future training whenever the VLM misses a real tiny wrapper. Replaced by **human one-click approval** in the Web UI. |
| **Cut `Automold`** | Obsolete; `albumentations==2.0.8` already handles rain, glare, fog, Night IR noise, and compression artifacts. |

---

## 3. Model & Teacher-Student Strategy

| Role | Model | License | Where It Runs | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| **Task / Pseudo-Label Teacher** | **`exp_010` RF-DETR Small** (`mAP50=0.719`) | Apache-2.0 | Offline (Mac / Cloud) or Jetson | Auto-labels unlabeled frames, benchmarks edge CNNs, or deploys directly on Jetson/x86. |
| **Edge Student — Hailo Track** | **`YOLOX-S` / `YOLOX-Tiny`** (100% CNN) | Apache-2.0 | **Pi 5 + Hailo-8/8L/10H** (Continuous 5–10 FPS) | Compiles cleanly to INT8 `.hef` without deformable-attention ops; paired with `--zoom-cascade` for minute objects. |
| **Edge Student — Jetson / x86 Track** | **`exp_010` RF-DETR Small** (or `D-FINE-N`) | Apache-2.0 | **Jetson Orin Nano / x86** (Continuous 5–10 FPS) | Higher small-object mAP via TensorRT/ONNX; deformable-attention DETRs do **not** target Hailo `.hef`. |
| **Class-Agnostic Catcher** | **Static-Camera `MOG2` Background Diff** | Built-in | **On-Device (Pi/Edge CPU)** | Detects *any* new small stationary foreground blob left inside an actor's path or vehicle wake—even unseen litter types. Requires `MOG2` shadow filtering + chroma/gradient check, wake overlap, and **mandatory Stage-3 confirmation**. |
| **Confirmation Judge (Stage 3)** | **Option A (Phase 1):** `Qwen2-VL-2B` (Hailo VLM API) / `Qwen2.5-VL-3B`<br>**Option C (Phase 1):** Cloud VLM API (`<₹10/mo`)<br>**Option B (Phase 2+):** Tiny Binary CNN Crop Verifier *(after 500+ real `(T_before, T_after)` pairs)* | Apache-2.0 / API | **On-Device (Async) or Cloud** | Validates drop crops at full detail to kill false positives without stalling Stage 2. |

---

## 4. Data Engine & Synthesis Safeguards

1. **Base Dataset & Ablation First:** Start from the existing `v6` dataset (18.2k images). Run the `syn_ctx` / `syn_env` ablation on `v6` *before* building new synthetic pipelines.
2. **Domain Randomization (`albumentations==2.0.8`):** Apply `edge_robust` weather/lighting/camera augmentations (rain streaks, wet-road glare, fog, Night IR grain, headlight flares, perspective warp, H.264/JPEG artifacts).
3. **Hardened Copy-Paste Synthesis (Train Split Only — 0% in Val/Test):**
   * Only build if `v6` ablation proves minute-litter recall needs it.
   * **Native-Res First:** Paste SAM 2 cutouts at native resolution, then apply downscale + blur + noise + JPEG compression to the *entire composite image* last (eliminates sharpness/halo shortcuts).
   * **Distractor Pasting:** Paste an equal number of *non-litter* cutouts (leaves, stones, shadows) with empty labels through the exact same pipeline so the model cannot cheat on paste edges.
   * **Artifact Probe:** Train a tiny binary classifier to distinguish pasted vs. real crops; require **AUC < 0.75** before mixing into training.
4. **Human-in-the-Loop Hard Negatives:** Save Stage-3 rejections to a staging queue in the Web UI; only human-approved false positives move into `hard_negatives/` on the SSD.

---

## 5. Runtime Edge Pipeline (Continuous, Static-Camera Aware)

* **Frame Ingestion:** Zero-lag RTSP sub-stream (`10–15 FPS`, TCP) feeding a continuous **5–10s RAM ring buffer** (`collections.deque`, ~20–40 MB, zero SD wear) + 5-second stream-freeze watchdog.
* **Stage 2 (Continuous Detector + ByteTrack + Static Diff):**
  * Runs at **5–10 FPS** with **actor-anchored `--zoom-cascade`** (crops high-res zones around active actors/ground to spot minute litter).
  * **Night LED Control:** Triggers 12V/24V DC outdoor LED via GPIO 17 on `person` or `vehicle` during night hours, with a 30–60s hold timer and a **`0.5s` AEC settle + luma-delta spawn pause** (pauses *new* track spawns only while exposure is actively shifting, without dropping active actor tracks).
  * **Class-Agnostic Diff Guard:** Raw `MOG2` blobs are only promoted when shadow-filtered (chroma/gradient delta rejects pure darkening shadows), spatially overlapping a recent actor or vehicle wake, **and** confirmed by Stage 3 before alerting.
  * **Drop & Wake Trigger:**
    * *Pedestrians / Stopped Vehicles:* New `litter` (or gated static-background-diff blob) detaches and stays stationary for **1.5–2.0s** (`LITTER_DROPPED` → `CONFIRMED_ABANDONED` / `CANCELLED_PICKED_UP`).
    * *Moving Vehicles (up to 40 km/h):* Maintains a **5-second vehicle wake corridor** behind passing vehicles to catch tossed items that settle after the car has exited the frame.
* **Stage 3 (High-Resolution Crop Verification):**
  * **Avoid shrinking into a 2×2 `336×336` grid.** Instead, feed either:
    1. **2 separate tightly cropped frames** (`T_before` vs. `T_after`, centered on the drop zone), or
    2. A **tight `4×` litter zoom panel + context panels**.
  * Decoupled in an async worker queue with generous ByteTrack age tolerance so Stage 2 never loses tracks during verification.

---

## 6. Hardware Selection Gate (Do Not Buy Until Phase 1 Passes)

| Candidate Hardware | Best Fit When... | Trade-Offs |
| :--- | --- | --- |
| **Pi 5 (8GB) + Hailo-8/8L** | `YOLOX-S` / `YOLOX-Tiny` + `--zoom-cascade` matches `exp_010` within ~3 AP50, passes INT8 DFC (<3% drop), and Stage 3 uses a **cloud VLM** (or Phase-2 tiny CNN verifier). | Cheapest, lowest power; requires x86 Linux for `.hef` compilation. |
| **Pi 5 (8GB) + AI HAT+ 2 (Hailo-10H)** | Same as above, **AND** Phase 1 proves `Qwen2-VL-2B` at `336×336` achieves ≥80% recall on real tiny wrappers. | 100% offline VLM; single NPU fabric time-shares CNN & VLM; no M.2 NVMe slot. |
| **Jetson Orin Nano Super (8GB)** or **Indoor Intel N100/x86 Mini-PC** | `exp_010` RF-DETR Small stays far ahead on weird/minute litter variety and you want zero Hailo compiler friction. | Higher cost in India (Jetson ~₹47–57k); built-in NVMe; x86 mini-PC scales to 2–4 cameras easily. |

---

## 7. Phase 1 Validation Roadmap (Zero Hardware Spend)

1. **Step 1 — Capture Target Geometry (30 min):** Film 5–10 min from your actual **2.5–3.5 m front-gate angle** (day + dusk) with 10 staged drops (including minute wrappers + fast pass-bys) and 10 non-drops (bags, leaves, shadows, passing vehicles).
2. **Step 2 — Parallel Track Benchmark (1 day):**
   * **Hailo Track:** Benchmark `YOLOX-S` / `YOLOX-Tiny` (`Apache-2.0`, 100% CNN, trained on `v6` + `albumentations`) with `--zoom-cascade` + 5s vehicle wake corridor.
   * **Jetson / x86 Track:** Benchmark existing `exp_010_rfdetr_small_v6_512` (and optionally `D-FINE-N`, `Apache-2.0`) with the exact same cascade + wake logic.
   * Run the `v6` `syn_ctx`/`syn_env` ablation.
3. **Step 3 — Stage-3 `336×336` Simulation on Mac (0.5 day):** Test **Option A** (4-bit `Qwen2-VL-2B` / `Qwen2.5-VL-3B`) vs **Option C** (Cloud VLM API) on the real gate drop crops at `336×336` (2-crop vs. zoomed-panel layout). Defer Option B (binary CNN verifier) to Phase 2+ once 500+ real pairs exist.
4. **Step 4 — Compilation & Purchase Gate:** If choosing Hailo, verify x86 DFC INT8 `.hef` compilation (<3% mAP drop on 1,024 calibration images) before ordering hardware.
