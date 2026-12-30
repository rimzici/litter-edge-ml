# Technical Review — Edge Litter Detection v2 Plan

**Reviewed Plan:** [EDGE_LITTER_DISTILLATION_PLAN.md](EDGE_LITTER_DISTILLATION_PLAN.md)  
**Review Date:** `2026-12-30`  
**Role:** Principal Edge ML Architect & Computer Vision Reviewer

---

## Executive Verdict

The **core strategy** (offline heavy teacher → fast CNN on-device + local VLM confirmation judge) is directionally smart for Raspberry Pi 5 + Hailo-10H, **but the plan is currently over-engineered in Stage 2 training (DINOv3 SSL + P2 head + SAM 2 synthesis), under-engineered in Stage 2→3 runtime mechanics (moving vehicles, VLM quadrant resolution, Hailo VDevice locking, self-poisoning hard-negative feedback), and introduces multiple restrictive-license traps** that contradict `AGENTS.md`.

---

## 1. DINOv3 Distillation ROI (`LightlyTrain` → ~2.5M CNN)

**Verdict: Low ROI right now — Cut from Phase 1.**

* **Why standard pretraining + pseudo-labeling gets ~95% of the result at 10% of the effort:**
  * Self-supervised feature distillation (`LightlyTrain` + DINOv3) shines when you have **<1,000 labeled images and 20k–100k+ unlabeled frames from the exact target domain**. You already have **18,193 labeled images** in Dataset `v6` and *zero* unlabeled frames from your target street yet.
  * A `~2.5–3M` nano CNN backbone has severe representational bottlenecking; distilling an `86M–304M` ViT (`vitb16`/`vitl16`) into it requires **100–300 epochs on 10k–50k+ unlabeled frames** on Linux CUDA just to pretrain the backbone — and still discards COCO detection neck/head initialization.
  * **Strictly better distillation:** You *already* trained `exp_010_rfdetr_small_v6_512` (`mAP50=0.719`, `Litter AP50=0.599`, `SmallR=0.611`, `Apache-2.0`). Using it for **task-level pseudo-labeling / response distillation** on unlabeled street frames transfers exact 3-class localization rather than generic SSL features, runs on your Mac or any cheap GPU, and needs zero custom SSL infrastructure.
* **`distillationv1` vs `v2/v3` caveat:** Single-vector / final-map cosine distillation (`v1`) under-transfers fine spatial detail needed for `15×15 px` trash; dense multi-scale token alignment helps more but scales compute and unlabeled-data needs even further.
* **Triple Licensing Trap (conflicts with `AGENTS.md`):**
  1. `LightlyTrain` is **AGPL-3.0**.
  2. Meta's **DINOv3** uses a **custom DINOv3 license** (LightlyTrain's own docs advise using **DINOv2** for `Apache-2.0`).
  3. Ultralytics `YOLOv8n`/`YOLO11n` are **AGPL-3.0**, and Section 3 re-introduces **DataCluster India**, **IDD**, and **BDD100K** (restrictive/research terms we specifically removed in `v6`).
  * *Permissive alternative:* `YOLOX-S`/`Tiny` (`Apache-2.0`) or `RT-DETR-R18` (`Apache-2.0`) + `v6` + pseudo-labels from `exp_010` (`Apache-2.0`).

---

## 2. Minute-Litter & SAM 2 Copy-Paste Domain Gap

**Verdict: High overfitting risk if naive — keep capped and fix the compositing order.**

* **Hidden failure modes of `10×10–40×40 px` copy-paste:**
  1. **Paste-artifact / SNR shortcut:** Even with Poisson blending (`seamlessClone`), pasting crisp close-up TACO cutouts onto blurry street asphalt creates a detectable local sharpness/noise-floor discontinuity. A nano CNN learns the **paste boundary**, inflating synthetic val mAP while missing real low-contrast street wrappers.
  2. **Perspective & physics mismatch:** Random placement ignores ground plane foreshortening, contact occlusion, and drop shadows aligned to ambient light.
  3. **Tooling bloat:** `Automold` is an unmaintained 2018 codebase; `albumentations==2.0.8` (`MIT`) already covers rain, fog, shadows, blur, ISO noise, gamma, and JPEG — and we already measured **`+4.2 pts` low-light litter AP50** from it in `exp_009`.
* **Mandatory safeguards & better alternatives:**
  * Cap synthetics at **`<= 15–20%`** of train and **0%** in val/test.
  * **Always apply sensor degradation *after* compositing** (paste at native res → global downscale → blur → ISO noise → H.264/JPEG) to destroy the sharpness giveaway.
  * **Higher-ROI alternative to P2 or heavy synthesis:** Keep **native-res train crops** (already in `v6`) + **actor-anchored `--zoom-cascade`** at inference. Because littering only matters near a tracked `person`/`vehicle`, cropping `384×384` around active actors gives **3×–4× effective pixel density** on minute wrappers without full-frame SAHI latency.

---

## 3. Hailo-10H Compatibility & Bottlenecks

### A. Does a P2 (stride-4) head compile cleanly and stay fast in INT8?
* **Not cleanly, and it's a bad trade-off.**
  * Standard Hailo Model Zoo configs only cover 3 scales (`P3/P4/P5`). Adding `P2` forces manual ONNX graph slicing (4 `cv2`/`cv3` branch pairs before `DFL`/`Concat`), a custom 4-scale `nms_postprocess` JSON (`stride_4..32`), and custom `.alls` compiler directives.
  * At `640×640`, P2 creates a **`160×160` grid (`25,600` extra anchors — 4× total anchors)**, spiking DDR bandwidth, pushing CPU NMS overhead up on the Pi 5, and risking multi-context switching.
  * **INT8 quantization collapse:** Stride-4 layers carry low-amplitude, high-frequency activations that routinely degrade severely under PTQ INT8 unless you hand-tune `quantization_param` ranges or run QAT.
  * **Recommendation:** **Cut P2.** Standard `P3/P4/P5` + actor-anchored `--zoom-cascade` beats P2 on tiny litter with zero Hailo compiler surgery.

### B. Running Stage 2 (YOLO) + Stage 3 (`hailo-ollama` 2B–3B VLM) concurrently on one Hailo-10H
* **Two real runtime landmines:**
  1. **`HAILO_OUT_OF_PHYSICAL_DEVICES (74)`:** HailoRT enforces **one `VDevice` per process**. Running `hailo-ollama.service` in one process while a separate Python script opens `hailo.VDevice()` for Stage 2 crashes immediately unless both share HailoRT's multi-process scheduler (`GROUP_ID_SHARED`) or run via a single coordinated service.
  2. **Compute contention → ByteTrack starvation:** Hailo-10H's 8GB LPDDR4X easily holds both weights in RAM, **but there is only one NPU compute fabric**. During a `2.5–4.0s` VLM prefill/decode burst, Stage 2 stalls or drops to `~1–2 FPS`. If the person walks away or picks the item up during that stall, **ByteTrack loses ID continuity** and Tier 2a/2b breaks.
  * *Fix:* Decouple Stage 3 with a strict rate-limited queue (max 1 call / 10s, strictly after Tier 1), hold a ring-buffered frame backlog, and give ByteTrack a `4s` track-age tolerance during VLM bursts.

---

## 4. Hardware Verdict (Pi 5 + Hailo-10H vs. Alternatives)

Your region determines whether Pi 5 + AI HAT+ 2 actually wins on price:

| Option | Approx. Cost (US / India) | Pros | Hidden Catch |
| --- | --- | --- | --- |
| **Pi 5 8GB + AI HAT+ 2 (Hailo-10H)** | `~$297` / **`~₹20–27k`** | Best **India BOM cost** for 100% offline local VLM; low idle power (~8–12W); native GPIO. | Proprietary x86-only DFC `.hef` compiler; CNN-only sweet spot (rules out `exp_010` RF-DETR); VDevice contention between YOLO and `hailo-ollama`. |
| **Jetson Orin Nano Super 8GB** | **`$249`** / `~₹47–57k` | **Cheaper than Pi+HAT2 in US**; 67 TOPS INT8 + 102 GB/s LPDDR5; runs your **existing `exp_010_rfdetr_small_v6_512_fp16.onnx`** natively in TensorRT + `Qwen2.5-VL-3B` smoothly. | Heavy import markup in India; needs USB relay or 3.3V GPIO level shifter. |
| **Used x86 Mini-PC (Intel N100/N97 or i5 + LP GPU)** | `~$150–250` / **`~₹15–25k`** | Standard Linux + ONNX/OpenVINO/CUDA; **built-in NVMe SSD** (no SD-card wear); zero `.hef` compiler pain. | Slightly higher power (15–35W); needs a ₹200 USB-to-relay module for the 12V LED. |
| **Hybrid Stage-3 (Pi 5 + Hailo-8L / N100 + Cloud VLM API)** | **`~$140` / `~₹12–15k`** | Stage 3 fires only ~5–30×/day → cloud VLM costs **`<₹10/month`** AND gives 10× stronger reasoning than a 2B INT4 VLM on tiny trash. | Requires internet (not air-gapped) and sends cropped alert frames to an API. |

* **Bottom line:** If 100% offline + India budget is mandatory, **Pi 5 + Hailo-10H** makes sense *only if* you commit to a standard P3–P5 CNN (no RF-DETR, no P2). If you have US access or value ML velocity over saving ₹20k, **Jetson Orin Nano Super** immediately deploys `exp_010` (`mAP50=0.719`) today. If brief cloud API calls on rare Tier-1 triggers are acceptable, **drop the `$200` Hailo-10H entirely** and run a `7B+/Flash` cloud VLM for pennies/month.

---

## 5. 3-Stage Pipeline Blind Spots

1. **Fast vehicles (moving car / bike / auto toss at 30–50 km/h):**
   * At `10 FPS`, a `40 km/h` vehicle moves `1.1 m/frame`. When a thrown wrapper finishes bouncing `1.5–2.0s` later, the vehicle is **20 m away (out of frame)** and the wrapper is **4–6 m from its last bbox**. Instantaneous radius `R` around active actors will **miss ~90% of vehicle-toss littering**.
   * *Fix:* Maintain a **5-second spatial wake corridor** (union of recent vehicle trajectories) so any new stationary object settling inside a recent vehicle's path triggers Tier 1 even after the vehicle leaves.
2. **Tiny wrappers disappearing in the `768×768` 2×2 VLM storyboard (CRITICAL):**
   * Each quadrant is `384×384`. Cropping the full union of `person/car + litter (+30% pad)` (e.g., `900×500 px`) and scaling into `384×384` shrinks a `20×20 px` wrapper to **`~8×8 px` — smaller than a single `14×14` patch in Qwen2.5-VL!**
   * The VLM will be blind to it, output `{"is_littering": false}`, **and your self-improving loop will auto-save that real litter into `hard_negatives/` — actively poisoning future retraining!**
   * *Fix:* Make the storyboard **3 context quadrants (`T1, T2, T4`) + 1 high-zoom `4×` crop tightly centered on the litter bbox**, AND **never auto-ingest VLM rejections into training `hard_negatives/` without human click-approval in the Web UI**.
3. **Stage 1 Motion Gate + LED Blind Window = `2.5–3.0s` dead zone:**
   * `1–2 FPS` motion gate (`0.5–1.0s` wakeup) + `2.0s` LED blind window = **`2.5–3.0s` completely blind** right when a passerby or scooter tosses trash. Since the Pi 5 sits indoors on mains + UPS, Stage 1 saves only `~1–2W` (`<₹15/month`).
   * *Fix:* **Cut Stage 1** (run Stage 2 continuously at `5–8 FPS`), and replace the hard `2.0s` blind window with a **0.5s frame-luma-delta gate** that only pauses *new* track spawns while exposure is actively shifting.
4. **Occlusion during the `1.5–2.0s` stationary timer:** A second pedestrian or the litterer's legs blocking the item for `0.5s` resets naive timers; add a `1.5s` occlusion grace period on `SPAWNED` candidates.

---

## 6. Missing Varieties & Real-World Edge Cases

* **Litter types:** Multi-piece / burst dumps (spilled garbage bag spawning 10 overlapping tiny boxes), wind-blown rolling plastic bottles/polythene bags (never stationary for `1.5s`, or blowing *in* from off-screen and stopping beside an innocent passerby), liquid/food spills (no rigid box).
* **Drop mechanisms:** Throws **over a compound wall or from a balcony** (no actor ever enters the camera FOV), throws from moving 2-wheelers/cars, and **legitimate temporary placement** (delivery driver setting a parcel down for 5s, shopper tying shoes, roadside garbage bags placed at an actual municipal bin).
* **Environmental hazards:** Raindrops/spiderwebs/insects directly on the lens, **wet monsoon asphalt specular reflections** (shimmering bright white puddles mimic crushed paper/cups at night), **stray dogs/cows/crows** dragging trash from outside the ROI into frame, and cheap 12V LED PWM flicker / oncoming vehicle high-beams.

---

## 7. Prioritized Recommendations

### Keep / Change / Cut

| Decision | Item | Rationale |
| --- | --- | --- |
| **KEEP** | Indoor/outdoor split (PoE camera + 12V DC LED only outside, UPS indoors) | Best reliability/thermal design for monsoon + summer heat. |
| **KEEP** | RAM ring buffer (`5s` deque) + USB 3.0 SSD for clips | Prevents microSD wear; zero downside. |
| **KEEP** | FastAPI Web UI with ROI polygon, LED controls, and **human-clicked** "Mark FP" | High leverage; human-reviewed `hard_negatives/` actually improves models. |
| **KEEP** | Two-tier drop state machine + `albumentations==2.0.8` `edge_robust` | Already validated (`7/7` live webcam, `+4.2 pts` low-light litter AP50). |
| **CHANGE** | Stage 2 student & teacher → **`exp_010` pseudo-labels + permissive CNN (`YOLOX-S` or `RT-DETR-R18`, `Apache-2.0`)** + actor-anchored `--zoom-cascade` | Eliminates AGPL/DINOv3 license risk, avoids P2 INT8 collapse, gives higher tiny-litter recall. |
| **CHANGE** | Stage 3 storyboard → **3 context panels + 1 tight `4×` litter zoom panel**; **human-in-the-loop** before `hard_negatives/` | Prevents VLM blindness on `<15 px` wrappers and stops self-poisoning feedback loops. |
| **CHANGE** | Vehicle association → **5s spatial wake corridor** instead of instantaneous radius `R` | Required to catch moving-vehicle litter tosses. |
| **CHANGE** | LED transition → **0.5s luma-delta spawn pause** (no full pipeline blind window) | Avoids missing drops during LED turn-on. |
| **CUT** | **DINOv3 + `LightlyTrain` SSL pretraining** (for Phase 1) | High compute/complexity, AGPL + custom license, minimal gain over COCO + `exp_010` pseudo-labeling on 18k labeled frames. |
| **CUT** | **P2 (stride-4) detection head** | 4× anchor bloat, manual Hailo `.alls` pain, severe INT8 fragility; `--zoom-cascade` is strictly better. |
| **CUT** | **Stage 1 motion gate** (on mains-powered indoor Pi) | Saves ~1–2W while creating fatal wakeup lag on fast drops. |
| **CUT** | **`Automold`** + restrictive datasets (`DataCluster`, `IDD`, `BDD100K`) | Redundant with `albumentations==2.0.8` (`MIT`) and violates permissive-license policy. |
| **CUT** | **Auto-promoting VLM rejections straight into training `hard_negatives/`** | Classic silent data-poisoning loop whenever the 2B–3B VLM misses tiny trash. |

---

### Minimal-Risk Phase 1 Validation Experiment (`$0`, ~2–3 Days, Before Buying Hardware)

1. **Capture real target geometry first (`30 min`, `$0`):** Record 5–10 minutes on your phone from the **actual 2.5–3.5 m mounting height/angle** overlooking your street/gate (day + dusk): 10 staged drops (walking, fast pass-by, tiny wrappers) + 10 non-drops (carrying bags, passing cars, shadows/leaves).
2. **Test Stage 2 without distillation (`1 day`):**
   * Evaluate your existing **`exp_010_rfdetr_small_v6_512`** (`Apache-2.0`) AND a standard COCO-pretrained CNN (e.g., `YOLOX-S` or `YOLO26n` on `v6` + `edge_robust`, **no DINOv3, no P2**) with `--zoom-cascade` on those real clips.
   * **Gate:** Only consider DINOv2 SSL distillation later if Stage-2 recall on real staged drops is `< 85%`.
3. **Simulate Stage 3 locally on your Mac (`0.5 day`, `$0`):**
   * Run **`Qwen2.5-VL-3B` (4-bit via Ollama)** on the `3 context + 1 tight litter zoom` storyboard for every Stage-2 trigger from your real clips. Measure VLM true-positive retention vs false-positive rejection.
   * **Gate:** If 3B INT4 misses >20% of real tiny-wrapper drops even with the zoomed 4th panel, switch Stage 3 to a **cloud VLM API (`<₹10/month`)** and save `$200` on the Hailo-10H.
4. **Verify `.hef` compilation *before* ordering Hailo-10H (`0.5 day`, `~$1` cloud x86 VM):**
   * Compile your winning Stage-2 CNN `.onnx` with Hailo's free DFC Docker on a temporary x86 Linux VM using `exports/int8_calib_v6_600` (expand to `1,024` imgs) and check Hailo emulator INT8 mAP drop (`< 3%`). Only buy the Pi 5 + AI HAT+ 2 once `.hef` accuracy is proven.
