# Quality Stress Evaluation Report

- **Model:** `experiments/exp_005_yolo26n_v3_960/weights/best.pt`
- **Dataset:** `configs/dataset_v3.yaml` (split: `test`)
- **Config:** `imgsz=960`, `conf=0.001`, `eval_conf=0.25`

| Profile | Images | mAP50 | Person AP50 | Vehicle AP50 | Litter AP50 | Litter P | Litter R | Litter F1 | Small Litter R | Hard-Neg FPPI | Elapsed (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 250 | 0.790 | 0.775 | 0.814 | 0.781 | 0.712 | 0.754 | 0.732 | 0.314 | 0.239 | 4247.1 |
| compressed_480p | 250 | 0.652 | 0.623 | 0.587 | 0.747 | 0.668 | 0.734 | 0.699 | 0.371 | 0.479 | 4240.3 |
| motion_blur | 250 | 0.578 | 0.474 | 0.635 | 0.625 | 0.814 | 0.420 | 0.554 | 0.114 | 0.068 | 5148.9 |
| low_light_ir | 250 | 0.428 | 0.354 | 0.438 | 0.493 | 0.613 | 0.457 | 0.524 | 0.314 | 0.641 | 6879.1 |
| combined_worst | 250 | 0.519 | 0.435 | 0.425 | 0.695 | 0.712 | 0.647 | 0.678 | 0.229 | 0.350 | 8142.9 |
