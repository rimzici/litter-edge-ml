# Quality Stress Evaluation Report

- **Model:** `/Volumes/T7/hobbies/litter-edge-ml/experiments/exp_007_yolo26s_v5_960/weights/best.pt`
- **Dataset:** `/Volumes/T7/hobbies/litter-edge-ml/configs/dataset_v5.yaml` (split: `test`)
- **Config:** `imgsz=960`, `conf=0.001`, `eval_conf=0.25`

| Profile | Images | mAP50 | Person AP50 | Vehicle AP50 | Litter AP50 | Litter P | Litter R | Litter F1 | Small Litter R | Hard-Neg FPPI | Elapsed (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 300 | 0.576 | 0.521 | 0.651 | 0.558 | 0.676 | 0.494 | 0.571 | 0.442 | 0.095 | 10538.5 |
| compressed_480p | 300 | 0.518 | 0.444 | 0.588 | 0.523 | 0.687 | 0.433 | 0.531 | 0.371 | 0.103 | 10083.0 |
| motion_blur | 300 | 0.439 | 0.306 | 0.544 | 0.467 | 0.696 | 0.363 | 0.477 | 0.362 | 0.052 | 11342.6 |
| low_light_ir | 300 | 0.461 | 0.356 | 0.566 | 0.460 | 0.641 | 0.376 | 0.474 | 0.356 | 0.250 | 14433.4 |
| combined_worst | 300 | 0.473 | 0.325 | 0.558 | 0.537 | 0.711 | 0.438 | 0.542 | 0.368 | 0.060 | 16995.6 |
