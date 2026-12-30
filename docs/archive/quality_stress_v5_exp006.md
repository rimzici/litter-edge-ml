# Quality Stress Evaluation Report

- **Model:** `/Volumes/T7/hobbies/litter-edge-ml/experiments/exp_006_yolo26n_v4_960/weights/best.pt`
- **Dataset:** `/Volumes/T7/hobbies/litter-edge-ml/configs/dataset_v5.yaml` (split: `test`)
- **Config:** `imgsz=960`, `conf=0.001`, `eval_conf=0.25`

| Profile | Images | mAP50 | Person AP50 | Vehicle AP50 | Litter AP50 | Litter P | Litter R | Litter F1 | Small Litter R | Hard-Neg FPPI | Elapsed (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 300 | 0.573 | 0.471 | 0.617 | 0.632 | 0.724 | 0.537 | 0.617 | 0.429 | 0.086 | 5166.3 |
| compressed_480p | 300 | 0.520 | 0.387 | 0.565 | 0.608 | 0.759 | 0.493 | 0.598 | 0.365 | 0.060 | 6303.4 |
| motion_blur | 300 | 0.452 | 0.310 | 0.525 | 0.520 | 0.755 | 0.380 | 0.506 | 0.347 | 0.069 | 7578.6 |
| low_light_ir | 300 | 0.442 | 0.286 | 0.522 | 0.518 | 0.714 | 0.444 | 0.547 | 0.411 | 0.181 | 10828.9 |
| combined_worst | 300 | 0.484 | 0.304 | 0.533 | 0.615 | 0.767 | 0.486 | 0.595 | 0.365 | 0.078 | 13493.7 |
