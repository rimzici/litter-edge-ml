# Dataset `v6` Report — Permissive-License Build

- **License Policy:** Strict allowlist (`CC BY 4.0`, `CC BY 2.0`, `Apache-2.0`, `Public Domain`, `CC0` only).
- **Teacher Auto-Labeler:** `rfdetr:RFDETRBase` (Apache-2.0, cached at `/Volumes/T7/hobbies/litter-edge-ml/data/cache/teacher_rfdetr`).
- **Leakage Check:** `PASSED` (`groups=8764`).
- **Val/Test Purity:** `val_test_crop_count=0`, `val_test_synthetic_count=0`.

## Split Summary

| Split | Total Imgs | Real Imgs | `person` Boxes | `vehicle` Boxes | `litter` Boxes | Empty BG |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `train` | 18193 | 10384 | 6099 | 4858 | 80142 | 325 |
| `val` | 1236 | 1236 | 430 | 302 | 7282 | 40 |
| `test` | 1628 | 1628 | 449 | 517 | 9712 | 40 |

## Surviving Real Sources

- `coco_val2017_comm`: **636**
- `garbage_detection_6cls`: **982**
- `openimages_ccby`: **1981**
- `plastopol`: **2399**
- `plitterstreet`: **4986**
- `taco_kaggle`: **1492**
- `uavvaste_hf`: **772**
