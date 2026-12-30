# Quality Stress Evaluation Report

- **Model:** `experiments/exp_010_rfdetr_small_v6_512/weights/best.pth`
- **Dataset:** `configs/dataset_v6.yaml` (split: `test`)
- **Config:** `imgsz=512`, `conf=0.001`, `eval_conf=0.25`

| Profile | Images | mAP50 | Person AP50 | Vehicle AP50 | Litter AP50 | Litter P | Litter R | Litter F1 | Small Litter R | Hard-Neg FPPI | Elapsed (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 300 | 0.721 | 0.660 | 0.913 | 0.589 | 0.517 | 0.646 | 0.575 | 0.525 | 0.186 | 13645.3 |
| compressed_480p | 300 | 0.709 | 0.648 | 0.917 | 0.561 | 0.516 | 0.612 | 0.560 | 0.467 | 0.314 | 13225.5 |
| motion_blur | 300 | 0.666 | 0.606 | 0.904 | 0.490 | 0.520 | 0.525 | 0.522 | 0.428 | 0.267 | 11994.3 |
| low_light_ir | 300 | 0.662 | 0.631 | 0.882 | 0.473 | 0.493 | 0.510 | 0.501 | 0.391 | 0.384 | 17912.8 |
| combined_worst | 300 | 0.682 | 0.609 | 0.888 | 0.548 | 0.516 | 0.599 | 0.554 | 0.459 | 0.419 | 20469.1 |
