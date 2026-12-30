# Independent Technical Review: Edge Litter Detection v2 Plan

**Reviewed:** [EDGE_LITTER_DISTILLATION_PLAN.md](./EDGE_LITTER_DISTILLATION_PLAN.md). The path you gave, `plans/edge_litter_detection_v2_plan.md`, does not exist. This is the only plan in `plans/`, and its title is "Edge Litter Detection v2".
**Cross-checked against:** [PLAN.md](../docs/PLAN.md), [benchmark_v6_rfdetr_vs_yolo26.md](../docs/benchmark_v6_rfdetr_vs_yolo26.md), [dataset_v6_report.md](../docs/dataset_v6_report.md), [AGENTS.md](../AGENTS.md)

---

## 0. Executive Verdict

> [!WARNING]
> The plan spends effort on the wrong bottleneck. Your limit on minute litter is **pixels on target and the event logic**, not how much the backbone knows. Three of the four headline components (DINOv3 distillation, a P2 head, and an on-NPU VLM judge) are expensive. They have unproven ROI, and two of them bring licensing or hardware risk. Meanwhile the plan ignores the cheapest and strongest signal you have: **a static camera, so any new object that sits still near a person or vehicle is a strong candidate.**

Blunt findings:

1. **The plan goes backwards against your own data.** RF-DETR Small @ 512 reached `mAP50=0.719` and `litter AP50=0.599`. YOLO26n @ 960 reached `0.613 / 0.554`, and YOLO26s @ 960 reached `0.639 / 0.585`. A YOLOv8n/11n student (~2.5–3M params) will most likely land at **≈0.58–0.65 mAP50**, not "96–100% mAP preserved". That claim has no evidence behind it.
2. **The licensing contradicts AGENTS.md.** Ultralytics YOLOv8/YOLO11 is **AGPL-3.0**. LightlyTrain is **AGPL-3.0** (a commercial license is available). DINOv3 uses Meta's custom, gated **DINOv3 License**, which is not AGPL but also not on your allowlist. Several proposed datasets break the `v6` allowlist (details in §1.3).
3. **The on-device VLM rests on a false premise.** `hailo-ollama` is a text-LLM endpoint. VLMs such as Qwen2-VL-2B run through Hailo's separate VLM app path. The NPU runs one model context at a time, so Stage 2 and Stage 3 **time-share** the chip. They do not run in parallel.
4. **A 2×2 storyboard at 336 px makes minute litter invisible.** A 14 px wrapper in the source frame shrinks to about 3–6 px in a 168 px quadrant (§5.3). The judge cannot confirm what it cannot see.
5. **The self-improving loop poisons itself.** If VLM rejections feed `hard_negatives/` automatically, every VLM false rejection becomes a training label that teaches the detector to miss the hardest true drops.

---

## 1. DINOv3 Distillation ROI

### 1.1 Will COCO-pretrained YOLO plus strong synthesis get about 95% of the result? Yes, very likely.

| Factor | Why distillation ROI is low *here* |
| --- | --- |
| **Labelled data volume** | You have 18.2k train images and 80k litter boxes. SSL and distillation pretraining gains shrink sharply once labels pass ~10k. The gains are largest in label-starved regimes. |
| **Capacity mismatch** | ViT-B/L (86–300M params) into a ~3M CNN. The student cannot hold the teacher's dense features. Most of the transferable gain comes from domain adaptation, not "more knowledge". |
| **Unlabelled domain** | Distillation pays off when the unlabelled set is **your target camera footage** (CCTV angle, H.264, IR). The plan proposes "street frames + synthetic backgrounds". That is generic data, and COCO pretraining already covers it. |
| **Compute** | LightlyTrain guidance is roughly 100–3,000+ epochs with large batches (128–2,048) on 10k–100k+ images, on Linux and CUDA. On an 18 GB Mac that is not practical. Plan on rented GPUs. |
| **You already use a foundation backbone** | RF-DETR uses a DINOv2 backbone. Your flagship already has foundation-model features. |

**Expected gain:** about +0–2 litter AP50 on real `v6 test` for a nano CNN. It could be +3–5 only on target-domain night/IR footage, and only with 50k+ unlabelled frames from your own cameras.

### 1.2 Caveats

- **Method version:** LightlyTrain has gone `distillationv1` → `v2` (faster, tuned for DINOv2 teachers and dense tasks) → the current default `distillation` (v3, ≥0.15). Do not hard-code a version. Pin the LightlyTrain release and record the method in `training_config.json`. Community reports suggest DINOv3 teachers have sometimes worked better with `v1`, so treat the version as a hyperparameter and ablate it.
- **Schedule:** short runs of 10–50 epochs often give **negative or no transfer** compared with plain COCO weights. Distilling also replaces the COCO-pretrained detector neck and head init with a backbone-only init. You can lose the COCO person/vehicle priors that your catastrophic-forgetting rule depends on.
- **Teacher size:** `vitl16` buys little over `vitb16` for a 3M student and roughly triples teacher cost. If you distill at all, use ViT-S or ViT-B.

### 1.3 Licensing traps (the plan lists none)

| Component | License | Status vs AGENTS.md |
| --- | --- | --- |
| YOLOv8n / YOLO11n (Ultralytics) | **AGPL-3.0** (Ultralytics also asserts it over trained weights) | ❌ Conflicts with "prefer permissive detector frameworks". Your earlier `exp_006/007` YOLO26 runs carry the same issue. |
| LightlyTrain | **AGPL-3.0** / commercial | ❌ Not on the allowlist |
| DINOv3 weights | Meta **DINOv3 License** (custom, gated) | ⚠️ Not on the allowlist. Must be read and recorded. |
| SAM 2 | Apache-2.0 | ✅ |
| GroundingDINO | Apache-2.0 | ✅ |
| IDD (India Driving Dataset) | Research / non-commercial terms | ❌ |
| BDD100K | Non-commercial (UC Berkeley terms) | ❌ |
| DataCluster India | Unclear / proprietary | ❌ Until verified |
| "Street-walk frames" (YouTube) | Copyrighted | ❌ |
| Automold | Verify upstream (it is also redundant: Albumentations already ships `RandomRain/Fog/SunFlare/Shadow` derived from it) | ⚠️ Cut |
| Qwen2-VL-2B | Apache-2.0 | ✅ |
| Llama 3.2 (if used in Stage 3) | Llama Community License | ❌ |

**Permissive replacements for the edge student**, all from your AGENTS.md list and all CNN or hybrid models that compile on Hailo: **YOLOX-Nano/Tiny** (Apache-2.0, in the Hailo Model Zoo), **D-FINE-N / DEIM-D-FINE-N** (Apache-2.0, ~4M params, HGNetv2 CNN backbone), and **RTMDet-tiny** (Apache-2.0).

---

## 2. Minute-Litter Copy-Paste and the Domain Gap

### 2.1 How SAM 2 copy-paste fails at 10–40 px

1. **Learning paste artifacts.** Poisson blending shifts colours and leaves halos. Alpha edges stay sharper than the surrounding camera blur. Source cutouts (TACO/close-ups) are high-res, flash-lit and in focus. The network learns "sharp, oddly lit blob = litter" and then shows high recall on synthetic data and low recall on real data.
2. **Inconsistent scale and perspective.** Uniform 10–40 px sampling ignores the ground-plane depth gradient. A 40 px item at the horizon and a 10 px item at the bottom of the frame are physically implausible.
3. **Context violations.** Items get pasted on walls, vehicle roofs or in the sky. Litter belongs on ground, kerbs, gutters and drain edges.
4. **Camera pipeline order.** If blur, noise and JPEG are applied to the cutout only, the cutout's statistics differ from the background's.

### 2.2 Safeguards (do all of them, all cheap)

- **Paste first, then degrade.** Composite at native res → anti-aliased downscale → apply the *whole-image* camera pipeline (sensor noise, motion blur, H.264/JPEG re-encode, IR mono) last.
- **Distractor pasting.** Paste an equal number of **non-litter** cutouts (leaves, stones, shadows, bottle caps on vehicles, footwear) with *no* label, using the same pipeline. Then the paste artifacts carry no class signal. This is the single most effective safeguard.
- **Mixed blending.** Randomly choose between a Gaussian-feathered alpha (~60%), a hard alpha with blur (~20%) and Poisson (~20%). Never use only one method.
- **Ground-plane placement.** Use a per-background homography or depth estimate, and sample scale from the target camera's pixel-on-target curve (§2.3).
- **Artifact probe (a kill test).** Train a tiny binary classifier to tell real litter crops from pasted ones. If AUC is above ~0.75, the synthesis is leaking artifacts. Fix it before training the detector.
- **Ratio cap and ablation.** Keep synthetic data ≤30–40% of train and measure on your existing **100%-real** `val/test`. You already have `syn_ctx_*` and `syn_env_*` in `v6` but no ablation showing they help. Run that ablation first.

### 2.3 The physics that matter more than the head design

Rough figures for a 1080p, 90° HFOV camera:

| Distance | cm/px (native) | 7 cm wrapper, native | After resize to 640 | After resize to 960 |
| ---: | ---: | ---: | ---: | ---: |
| 5 m | ~0.52 | ~13 px | **~4.5 px** | ~6.7 px |
| 10 m | ~1.04 | ~7 px | **~2.3 px** | ~3.4 px |

A **P2 head cannot recover pixels that the resize already threw away.** Ranked by value:

1. **Camera and optics** (4–8 MP, 50–70° HFOV aimed at the drop zone). This roughly doubles to triples pixels on target for about \$20–40 extra.
2. **Actor-conditioned crops at native resolution.** You already have `--zoom-cascade`. Drops happen *near a tracked person or vehicle*, so run the detector on a native-res crop around each actor's lower body / door zone and around the candidate location. It is cheaper than full-frame tiling and needs no new head.
3. **Static ROI tiling** (2–4 native-res tiles of the sidewalk/kerb ROI) on the NPU. A Hailo can run a nano detector at about 100+ FPS, so 4 tiles × 5 FPS is cheap.
4. **P2 head.** Only consider it after 1–3, and only if the event test (§7) still shows misses on 8–16 px objects.

---

## 3. Hailo-10H Compatibility and Bottlenecks

### 3.1 P2 (stride-4) head

- **Compiles?** Usually yes. The Dataflow Compiler (DFC) parses the conv, upsample and concat layers fine. But the stock YOLOv8 NMS config only knows strides `[8,16,32]`. You need a custom `nms_postprocess` JSON with `[4,8,16,32]` and must re-map the output layers yourself. Expect friction on every DFC or Model Zoo upgrade.
- **Speed:** at 640 the P2 grid is 160×160, which means **4.0× more anchors at that level (34k total vs 8.4k)** and roughly 1.5–2× more GFLOPs. Large high-res feature maps raise SRAM pressure and context switching. Decode and NMS run on the Pi CPU, and output traffic crosses PCIe Gen3 ×1. Benchmark it; do not assume.
- **INT8:** small, low-contrast objects are the **first** thing post-training quantization damages. Plan for DFC `optimization_level≥2` (needs an x86 GPU), finetune or QAT, and a calibration set weighted toward small litter. Gate on small-litter recall after quantization, not on mAP.

### 3.2 Running Stage 2 and Stage 3 on one Hailo-10H

- **Not concurrent:** the NPU runs one model context at a time. YOLO and the VLM are scheduled in turns, and each switch has a cost. While the VLM runs (vision encoder + prefill + ~20–40 JSON tokens, likely **several seconds** per query), the detector's FPS will **stall or jitter** unless you build scheduling priorities. That breaks the "1.5–2 s Tier 1" promise exactly during events, which is when you need tracking most.
- **Software path:** `hailo-ollama` is text-only. Multimodal Qwen2-VL goes through Hailo's VLM application/API path, so the plan's toolchain is wrong.
- **Memory:** the 8 GB on the HAT is enough for a 2B INT4 VLM plus a nano detector. Memory is not the bottleneck; **scheduling and latency** are.
- **Queue saturation:** at `litter conf=0.30`, `exp_010` already shows FPPI ≈0.17–0.25 per image on hard negatives. Even after temporal filtering, a busy Indian street can produce more candidates per minute than a multi-second VLM can clear. You need a static-FP memory and rate limiting (§5).

---

## 4. Hardware Verdict

| Option | Approx. cost (board + accelerator) | CNN vision | Your RF-DETR flagship | Local VLM | Verdict |
| --- | --- | --- | --- | --- | --- |
| **Pi 5 8GB + AI HAT+ 2 (Hailo-10H)** | ~\$210–225 | Roughly Hailo-8-class for CNNs, according to early reviews | Unproven compile path for DETR | Yes, but time-shared and with a separate toolchain | Pays for GenAI you probably shouldn't run on it |
| **Pi 5 4GB + AI HAT+ (Hailo-8L 13 TOPS)** | ~\$130–140 | A nano detector at 640 far exceeds 5–10 FPS, even with 4 tiles | ❌ | ❌ | **Cheapest scalable option if Stage 3 becomes a small crop classifier** |
| **Pi 5 + AI HAT+ (Hailo-8 26 TOPS)** | ~\$170 | Multi-camera headroom | ❌ | ❌ | Best option for one box serving 2–4 cameras |
| **Jetson Orin Nano Super 8GB** | ~\$249 | TensorRT FP16/INT8 | ✅ Already scripted (`compile_jetson_trt.sh`), DINOv2-based, Apache-2.0 | ✅ Qwen2.5-VL-3B via llama.cpp/MLC, CUDA flexibility | **Lowest-risk path for *variety* (your primary goal)** |
| RK3588 boards | ~\$100–150 | 6 TOPS NPU, rough toolchain | ❌ | Weak | Not worth the engineering time |

**Recommendation:** decide based on Phase 1 data, not now.

- If a **permissive nano CNN + crops** gets within ~3 litter AP50 of RF-DETR Small on your *event* test → **Pi 5 + Hailo-8/8L**, with Stage 3 as a CNN crop verifier.
- If the variety gap stays large → **Jetson Orin Nano Super with RF-DETR**. Your entire existing stack carries over unchanged, and it is the same price class as Pi 5 + HAT 2.
- **Scale by cameras per box, not boxes.** Your design already puts the compute indoors and the PoE camera outdoors. Litter events are rare, so one indoor box can serve 2–4 cameras, and cost *per camera* is the real metric. Put the savings into **better cameras** (§2.3).

---

## 5. 3-Stage Pipeline Blind Spots

### 5.1 Stage 1: motion gate (1–2 FPS)

- **Fast vehicles:** a car at 40 km/h crosses a 15 m FOV in about 1.3 s. A gate sampling at 1–2 FPS plus wake latency misses throws from moving vehicles almost entirely.
- **No pre-roll:** the gate wakes Stage 2 *after* motion starts, so `T1: before` does not exist. Keep a **continuous ring buffer** (5–10 s of full-res frames) regardless of gating.
- **Low power savings:** H.264 decode on the Pi CPU is the main cost and runs anyway. A nano detector on Hailo draws about 1–3 W. **Recommendation:** keep Stage 2 always on at 3–5 FPS and drop the gate, or use it only to switch 5→10 FPS.
- **Night IR noise:** insects attracted by the IR LED, raindrops, spider webs and IR-cut filter switching at dusk all fire false motion.

### 5.2 Stage 2: detector + ByteTrack (1.5–2 s)

- **The self-sabotaging LED:** switching a 12V LED on when a person or vehicle appears changes the scene's illumination mid-event. Auto-exposure jumps, any background model resets, and "before vs after" comparison becomes meaningless. Detection is also circular at night: you need to see the person to switch on the light that lets you see the person. **Use constant illumination** (always-on IR, or dusk-scheduled low white light).
- **ByteTrack is the wrong tool for static litter.** Its Kalman filter assumes motion. Tiny items flicker around the threshold, causing ID churn. Replace it with a **static-object persistence grid** (per-cell hit accumulation with decay) for litter, and keep ByteTrack for actors.
- **Items in flight are invisible.** A falling wrapper is a motion-blurred streak for <0.5 s. You detect it *after* it lands, so attribution must use the actor's proximity and trajectory at the time the object *appears*.
- **Self-occlusion:** the person stands over the item, or a parked or passing vehicle hides it, for longer than 2 s. The Tier 1 clock must pause while the candidate cell is occluded.
- **Pre-existing litter (a major issue for Indian streets):** a presence-based detector fires on baseline clutter constantly. The task is **new** litter, which is a change-detection problem. Maintain a "known static objects" map and alert only on deltas.
- **Class gaps:** COCO-derived `vehicle` has **no auto-rickshaw, e-rickshaw, handcart, cycle-rickshaw or bullock cart**. Your RF-DETR COCO teacher misses them, so in `v6` they become *unlabelled negatives*. Drops from autos and two-wheeler pillion riders are common, so this is a real failure mode.
- **Label circularity:** `v6` person/vehicle labels come partly from an RF-DETR teacher. Using RF-DETR again as the pseudo-label teacher *and* benchmark inflates person/vehicle AP. **Only litter AP is a clean human-annotated metric.** Report it as the primary number.

### 5.3 Stage 3: 2×2 VLM storyboard

- **Resolution:** a 336² canvas gives 168² per quadrant. A crop that holds both actor and item (~400 px in 1080p) is downscaled about 2.4× per quadrant, so a 7–14 px wrapper becomes **3–6 px**. The VLM is guessing.
- **2B VLMs reason poorly about time across grid panels.** They tend to answer "yes", hallucinate, and are sensitive to the prompt. Expect high variance in `is_littering`.
- **Better design:**
  1. a **before/after pair crop centred on the candidate cell at native res** (Siamese CNN change verifier or a MobileNetV4 crop classifier, ~1–3 ms on NPU, deterministic, measurable), plus
  2. optionally a VLM run **off the hot path** (an indoor box or nightly batch) to generate captions and review hard cases, never as the gate.
  If you keep a VLM, use visual prompting (draw a box on the candidate) and ask a narrow question ("Is there a new object on the ground inside the red box that was not there in the first image?").

### 5.4 Self-improving loop

- **Feedback poisoning:** sending VLM rejections straight to `hard_negatives/` systematically removes hard true positives. **Require human review** (a quick swipe UI) before anything enters training, and keep a fixed, frozen event test set that the loop never touches.
- **Privacy (India DPDP Act 2023):** auto-saving frames with identifiable people needs a retention policy, face blurring and crop-only storage.

---

## 6. Missing Varieties and Edge Cases

**Litter types**
- **Cigarette butts** (the most common litter worldwide, 2–4 px at range). State explicitly that they are *out of scope* unless the camera is close.
- **Gutka / pan-masala / shampoo sachets** (tiny, glossy, India-specific), **tobacco pouches**, **paan spit and liquid spills** (no bounding box; needs a change-mask or segmentation approach).
- **Organic waste:** banana and fruit peels, corn cobs, coconut shells, leaf plates. Decide whether this counts as "litter" and write it into the labeling spec.
- Tetra packs, crushed bottles, straws, masks, tissues, flyers, flower garlands, broken glass, festival debris (Diwali firecracker paper, Holi powder).
- **Bulk dumping:** garbage bags thrown from scooters ("throw-and-go") and construction debris. These are large, not minute, and the plan's small-object focus underweights them.

**Drop mechanisms**
- Thrown from a moving car or auto window, or by a two-wheeler pillion rider. Dropped from balconies or upper floors (actor outside the FOV).
- Kicked or wind-blown litter entering the frame (no dropper, so it is **an attribution false positive**). Animals (cows, dogs, crows) scattering bins.
- Sweepers and ragpickers moving or piling litter (false drops, or a missed `CANCELLED_PICKED_UP`). Vendors setting goods down. Bags placed temporarily, parcels, a person sitting.

**Environment and camera**
- IR-cut day↔night switching mid-event, headlight sweeps, low-sun glare, wet-road reflections imitating objects, monsoon downpour, dust or smog.
- Pole sway and camera shake (breaks static-object logic; needs stabilisation or ego-motion compensation), lens dirt and water droplets, insects on the IR lens.
- Crowds or market density (occlusion everywhere), parked vehicles occluding the kerb for hours.

---

## 7. Prioritized Recommendations

### 7.1 Keep / Change / Cut

| Component | Decision | Rationale |
| --- | --- | --- |
| 3 unified classes + teacher auto-labeling of actors | **Keep** | Prevents forgetting. Add the vehicle subtypes missing from COCO. |
| Source/dHash leakage-proof splits, 100%-real val/test | **Keep** | Your strongest asset |
| Hard-negative backgrounds (15–20%) | **Keep** | Add pre-existing-litter scenes as "no new event" negatives |
| Physics/climate augmentation | **Keep / Change** | Use built-in Albumentations 2.0.8 transforms. **Cut Automold.** |
| Calibration set 1,024+ stratified | **Keep / Change** | Weight it toward small litter and night IR. Gate on small-object recall after quantization. |
| Edge student = YOLOv8n/YOLO11n | **Change** | AGPL. Use **YOLOX-Tiny / D-FINE-N / RTMDet-tiny** (Apache-2.0), registered as `BaseDetector` plugins. |
| SAM 2 copy-paste | **Change** | Add distractor pasting, paste-then-degrade, ground-plane scale, an artifact probe, a ≤35% cap and an ablation |
| Datasets: IDD, BDD100K, DataCluster India, YouTube frames | **Change** | Replace with allowlisted sources plus **your own camera footage** (which you own) |
| ByteTrack for litter | **Change** | Use a static-object persistence grid. Keep ByteTrack for actors. |
| Presence-triggered Tier 1 | **Change** | Use a **"new static object near an actor"** delta logic (class-agnostic change detection ∧ detector) |
| Night LED switched on detection | **Change** | Constant illumination |
| Stage 1 motion gate at 1–2 FPS | **Change** | Always-on detector at 3–5 FPS plus a 10 s ring buffer |
| Hardware choice now | **Change** | Decide after Phase 1: Hailo-8/8L (CNN path) vs Jetson Orin Nano Super (RF-DETR path) |
| DINOv3 → YOLO distillation via LightlyTrain | **Cut (defer)** | Revisit only if you have ≥50k unlabelled frames *from your own cameras*, a permissive student, and Phase 1 shows a gap of more than 3 AP50. Run it as a 1-run, ≤24 GPU-hour experiment with a kill criterion. |
| P2 head | **Cut (defer)** | Do native-res actor crops and tiling first. Ship a P2 head only if the event test proves 8–16 px misses remain. |
| On-NPU 2–3B VLM storyboard judge | **Cut from the hot path** | Replace with a native-res before/after crop verifier. A VLM is optional, offline and for review only. |
| Auto hard-negative loop | **Change** | Human-in-the-loop review and a frozen event test set |

### 7.2 Revised minimal-risk Phase 1 experiment (~2 weeks, no new model training required)

**Question it answers:** *With the camera I will actually deploy, can existing models plus event logic catch staged drops, and which hardware path does that imply?*

| Step | Action | Output | Go / no-go |
| --- | --- | --- | --- |
| **1. Pixel budget** | Mount the real camera at the real height. Photograph a ruler and 3 reference items (cigarette pack, 7 cm sachet, 500 ml bottle) at near, mid and far points of the ROI. | px-on-target table | If the 7 cm sachet is <10 px native at the far edge → change camera, lens or aim **before** any ML work |
| **2. Staged drop set** | Over 3–5 sessions (day, dusk, night IR, plus rain if possible), perform **≥100 scripted drops**: 10+ litter types × {walking, standing, bicycle/two-wheeler, car window} × {near, far}. Add **≥50 non-drop decoys** (set bag down then pick up, phone drop and pickup, leaf blowing, sweeper). Log timestamps. Also record **≥24 h of unstaged footage** for the false-alert rate. | Frozen **event test set** (never trained on) | — |
| **3. Baselines (replay)** | Use the existing `live_litter_detector.py` replay with `exp_010` (RF-DETR S), `exp_009` (RF-DETR N), and one permissive CNN (YOLOX-Tiny, COCO-pretrained then finetuned on `v6`; the only new training, ~1 night). Run each at full frame and with `--zoom-cascade` / actor crops. | Event recall, Tier 1 latency, false alerts/hour, recall by item size bucket | Pick the candidate with the best recall at ≤1 false alert/hour |
| **4. Class-agnostic change baseline** | Implement a simple "new static blob near a recently present actor" detector (dual-rate background model + persistence grid) and run it on the same set. | Same metrics | If it covers most of the detector's misses → make it a first-class trigger |
| **5. Quantization check** | Compile the winning CNN to HEF (Hailo-8/8L or 10H) **or** RF-DETR to TensorRT on Jetson. Re-run the event set via ONNX and the target runtime. | Event-recall delta FP → INT8 | Gate: ≤3 pt drop in small-item event recall |
| **6. Stage 3 offline test** | On the Mac, run (a) the before/after crop verifier (tiny CNN trained on crops from step 2's *training-eligible* sessions only) and (b) Qwen2.5-VL-3B via MLX on 2×2 storyboards. Compare on the candidate events from step 3. | Fraction of false positives rejected vs fraction of true drops wrongly rejected | **Kill the VLM gate if it wrongly rejects >5% of true drops** or needs >3 s per query on target hardware |

**Decision after Phase 1:**
- Permissive CNN + crops within 3 AP50 / 5 event-recall points of RF-DETR → **Pi 5 + Hailo-8/8L**.
- Otherwise → **Jetson Orin Nano Super + RF-DETR** (existing stack).
- Only then consider synthesis scale-up, and distillation last, gated by the criteria above.

> [!IMPORTANT]
> Before any of this, update [PLAN.md](../docs/PLAN.md) and [README.md](../README.md) with the license findings in §1.3. Per AGENTS.md, nothing AGPL or non-allowlisted should be ingested without recording its license first.
