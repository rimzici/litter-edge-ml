# Quality Stress Evaluation Report

- **Model:** `/Volumes/T7/hobbies/litter-edge-ml/experiments/exp_007a_yolo26s_v5_640/weights/best.pt`
- **Dataset:** `/Volumes/T7/hobbies/litter-edge-ml/configs/dataset_v5.yaml` (split: `test`)
- **Config:** `imgsz=640`, `conf=0.001`, `eval_conf=0.25`

| Profile | Images | mAP50 | Person AP50 | Vehicle AP50 | Litter AP50 | Litter P | Litter R | Litter F1 | Small Litter R | Hard-Neg FPPI | Elapsed (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 300 | 0.524 | 0.435 | 0.572 | 0.565 | 0.667 | 0.519 | 0.584 | 0.399 | 0.052 | 5247.5 |
| compressed_480p | 300 | 0.487 | 0.388 | 0.526 | 0.546 | 0.678 | 0.496 | 0.573 | 0.365 | 0.112 | 6410.8 |
| motion_blur | 300 | 0.436 | 0.289 | 0.508 | 0.511 | 0.690 | 0.430 | 0.530 | 0.353 | 0.052 | 7702.4 |
| low_light_ir | 300 | 0.406 | 0.273 | 0.472 | 0.471 | 0.659 | 0.399 | 0.497 | 0.288 | 0.250 | 10978.6 |
| combined_worst | 300 | 0.443 | 0.289 | 0.490 | 0.550 | 0.675 | 0.491 | 0.569 | 0.359 | 0.069 | 13597.9 |
