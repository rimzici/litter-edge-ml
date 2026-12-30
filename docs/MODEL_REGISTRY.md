# Model & Hardware Registry

Single source of truth for switching detectors cleanly across hardware targets. Machine-readable definitions live in [configs/models.yaml](../configs/models.yaml) and [configs/hardware/](../configs/hardware/).

---

## Hardware Tracks

| Target ID | Hardware Profile | Supported Architectures | Default `imgsz` | Runtime / Compiler | Stage-3 Verifier |
| --- | --- | --- | ---: | --- | --- |
| `jetson_orin_nano` | [jetson_orin_nano.yaml](../configs/hardware/jetson_orin_nano.yaml) | `rfdetr`, `detr`, `cnn_100pct` | `512` | TensorRT FP16/INT8 (`exports/compile_jetson_trt.sh`) | `Qwen2.5-VL-3B` local CUDA or Cloud VLM API |
| `rpi5_hailo10h` | [rpi5_hailo10h.yaml](../configs/hardware/rpi5_hailo10h.yaml) | `cnn_100pct` only | `640` | Hailo DFC INT8 `.hef` (`exports/compile_hailo_hef.sh`) | Hailo VLM API (`336×336`, 2-crop) or Cloud VLM API |
| `mac_mps_dev` | [mac_mps_dev.yaml](../configs/hardware/mac_mps_dev.yaml) | `rfdetr`, `detr`, `cnn_100pct` | `512` | PyTorch MPS / ONNX CPU | Local Ollama / MLX-VLM (`Qwen2.5-VL-3B` 4-bit) |

---

## Model Matrix (`v6 test`, `1,628` Real Images)

| Profile | Status | Role | Architecture | License | Targets | `imgsz` / Opt `conf` | `mAP50` | `Litter` AP50 | `Litter` F1 | Stress (`clean → worst`) |
| --- | --- | --- | --- | --- | --- | :---: | ---: | ---: | ---: | :---: |
| **`rfdetr_small_512`** | `active` | flagship | `rfdetr` | `Apache-2.0` | `jetson_orin_nano`, `mac_mps_dev` | `512` / `0.35` | **0.719** | **0.599** | **0.610** | **0.721 → 0.682** |
| **`rfdetr_nano_384_robust`** | `active` | compact | `rfdetr` | `Apache-2.0` | `jetson_orin_nano`, `mac_mps_dev` | `384` / `0.35` | 0.682 | 0.544 | 0.576 | 0.672 → 0.651 |
| `yolox_s_hailo_v6` | `active` | hailo_cnn_candidate | `cnn_100pct` | `Apache-2.0` | `rpi5_hailo10h`, `jetson_orin_nano`, `mac_mps_dev` | `640` / `0.25–0.30` | 0.515 | 0.494 | 0.526 | 0.471 → 0.431 |
| `rfdetr_nano_384_base` | `archived` | baseline_rfdetr | `rfdetr` | `Apache-2.0` | `jetson_orin_nano`, `mac_mps_dev` | `384` / `0.40` | 0.684 | 0.540 | 0.572 | 0.661 → 0.634 |
| `yolo26s_v5_960` | `archived` | legacy_cnn_reference | `cnn_100pct` | `see_upstream` | `rpi5_hailo10h`, `jetson_orin_nano`, `mac_mps_dev` | `960` / `0.25` | 0.639 | 0.585 | 0.566 | 0.636 → 0.581 |
| `yolo26n_v4_960` | `archived` | legacy_cnn_compact | `cnn_100pct` | `see_upstream` | `rpi5_hailo10h`, `jetson_orin_nano`, `mac_mps_dev` | `960` / `0.25` | 0.613 | 0.554 | 0.541 | 0.624 → 0.535 |

---

## Programmatic Usage

```python
from scripts.detectors import create_detector_from_profile, list_model_profiles

# Discover active Jetson or Hailo candidates
print(list_model_profiles(target="jetson_orin_nano", status="active"))
print(list_model_profiles(target="rpi5_hailo10h"))

# Instantiate flagship detector (or pass use_onnx=True, prefer_fp16=True for edge ONNX)
det = create_detector_from_profile("rfdetr_small_512", device="mps")
```

## Promotion & Archival Lifecycle

1. **Train** a new run under `experiments/<run_id>/`.
2. **Verify** SHA256 on `weights/best.*`, delete intermediate `.ckpt` files, export ONNX, and DVC-push weights.
3. **Evaluate** on `v6 test` and write per-run reports strictly inside `experiments/<run_id>/reports/`.
4. **Register** the profile in [configs/models.yaml](../configs/models.yaml) with `license`, `targets`, `status`, and metrics; move superseded profiles to `status: archived`.
5. **Run** `python3 scripts/repo_hygiene.py --check` before committing.
