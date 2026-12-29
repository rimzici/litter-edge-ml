# Quality Stress Evaluation Report

- **Model:** `experiments/exp_006_yolo26n_v4_960/weights/best.pt`
- **Dataset:** `configs/dataset_v3.yaml` (split: `test`)
- **Config:** `imgsz=960`, `conf=0.001`, `eval_conf=0.25`

| Profile | Images | mAP50 | Person AP50 | Vehicle AP50 | Litter AP50 | Litter P | Litter R | Litter F1 | Small Litter R | Hard-Neg FPPI | Elapsed (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 250 | 0.805 | 0.787 | 0.850 | 0.778 | 0.730 | 0.748 | 0.739 | 0.343 | 0.094 | 4019.9 |
| compressed_480p | 250 | 0.723 | 0.663 | 0.753 | 0.753 | 0.736 | 0.702 | 0.719 | 0.371 | 0.060 | 4152.8 |
| motion_blur | 250 | 0.645 | 0.531 | 0.682 | 0.721 | 0.816 | 0.598 | 0.690 | 0.314 | 0.026 | 5026.4 |
| low_light_ir | 250 | 0.510 | 0.407 | 0.455 | 0.667 | 0.707 | 0.606 | 0.653 | 0.371 | 0.376 | 6724.6 |
| combined_worst | 250 | 0.559 | 0.447 | 0.503 | 0.728 | 0.753 | 0.683 | 0.716 | 0.314 | 0.248 | 8026.4 |
