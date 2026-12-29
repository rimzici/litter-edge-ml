# Quality Stress Evaluation Report

- **Model:** `experiments/exp_006_yolo26n_v4_960/weights/best.pt`
- **Dataset:** `configs/dataset_v6.yaml` (split: `test`)
- **Config:** `imgsz=960`, `conf=0.001`, `eval_conf=0.25`

| Profile | Images | mAP50 | Person AP50 | Vehicle AP50 | Litter AP50 | Litter P | Litter R | Litter F1 | Small Litter R | Hard-Neg FPPI | Elapsed (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 300 | 0.624 | 0.554 | 0.767 | 0.552 | 0.715 | 0.438 | 0.543 | 0.349 | 0.302 | 5506.6 |
| compressed_480p | 300 | 0.586 | 0.507 | 0.745 | 0.506 | 0.753 | 0.372 | 0.497 | 0.257 | 0.267 | 6428.4 |
| motion_blur | 300 | 0.488 | 0.406 | 0.686 | 0.371 | 0.734 | 0.217 | 0.335 | 0.206 | 0.384 | 7723.5 |
| low_light_ir | 300 | 0.540 | 0.514 | 0.679 | 0.428 | 0.715 | 0.309 | 0.432 | 0.243 | 0.244 | 10937.1 |
| combined_worst | 300 | 0.535 | 0.428 | 0.709 | 0.469 | 0.734 | 0.312 | 0.438 | 0.227 | 0.419 | 13408.3 |
