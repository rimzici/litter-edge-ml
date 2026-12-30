# Quality Stress Evaluation Report

- **Model:** `experiments/exp_009_rfdetr_nano_v6_robust/weights/best.pth`
- **Dataset:** `configs/dataset_v6.yaml` (split: `test`)
- **Config:** `imgsz=384`, `conf=0.001`, `eval_conf=0.25`

| Profile | Images | mAP50 | Person AP50 | Vehicle AP50 | Litter AP50 | Litter P | Litter R | Litter F1 | Small Litter R | Hard-Neg FPPI | Elapsed (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 300 | 0.672 | 0.591 | 0.900 | 0.525 | 0.492 | 0.571 | 0.529 | 0.445 | 0.407 | 9994.1 |
| compressed_480p | 300 | 0.666 | 0.595 | 0.892 | 0.510 | 0.493 | 0.550 | 0.520 | 0.423 | 0.419 | 9555.2 |
| motion_blur | 300 | 0.616 | 0.517 | 0.880 | 0.452 | 0.505 | 0.476 | 0.490 | 0.378 | 0.419 | 8313.8 |
| low_light_ir | 300 | 0.608 | 0.556 | 0.845 | 0.423 | 0.471 | 0.468 | 0.470 | 0.328 | 0.465 | 14027.8 |
| combined_worst | 300 | 0.651 | 0.578 | 0.870 | 0.504 | 0.504 | 0.545 | 0.524 | 0.416 | 0.453 | 16457.7 |
