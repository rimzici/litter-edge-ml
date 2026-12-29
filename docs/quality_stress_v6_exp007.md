# Quality Stress Evaluation Report

- **Model:** `experiments/exp_007_yolo26s_v5_960/weights/best.pt`
- **Dataset:** `configs/dataset_v6.yaml` (split: `test`)
- **Config:** `imgsz=960`, `conf=0.001`, `eval_conf=0.25`

| Profile | Images | mAP50 | Person AP50 | Vehicle AP50 | Litter AP50 | Litter P | Litter R | Litter F1 | Small Litter R | Hard-Neg FPPI | Elapsed (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 300 | 0.636 | 0.567 | 0.781 | 0.561 | 0.747 | 0.416 | 0.535 | 0.359 | 0.186 | 9292.2 |
| compressed_480p | 300 | 0.607 | 0.515 | 0.782 | 0.523 | 0.774 | 0.359 | 0.490 | 0.283 | 0.337 | 10219.5 |
| motion_blur | 300 | 0.525 | 0.423 | 0.741 | 0.411 | 0.753 | 0.262 | 0.389 | 0.273 | 0.244 | 11578.5 |
| low_light_ir | 300 | 0.558 | 0.542 | 0.711 | 0.420 | 0.685 | 0.311 | 0.428 | 0.294 | 0.326 | 15091.1 |
| combined_worst | 300 | 0.581 | 0.510 | 0.744 | 0.490 | 0.759 | 0.321 | 0.451 | 0.276 | 0.384 | 17661.0 |
