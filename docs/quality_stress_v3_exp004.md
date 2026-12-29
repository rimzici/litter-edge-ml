# Quality Stress Evaluation Report

- **Model:** `experiments/exp_004_yolo26n_v3_640/weights/best.pt`
- **Dataset:** `configs/dataset_v3.yaml` (split: `test`)
- **Config:** `imgsz=640`, `conf=0.001`, `eval_conf=0.25`

| Profile | Images | mAP50 | Person AP50 | Vehicle AP50 | Litter AP50 | Litter P | Litter R | Litter F1 | Small Litter R | Hard-Neg FPPI | Elapsed (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 250 | 0.795 | 0.789 | 0.810 | 0.785 | 0.729 | 0.770 | 0.749 | 0.429 | 0.231 | 4877.9 |
| compressed_480p | 250 | 0.696 | 0.647 | 0.665 | 0.776 | 0.769 | 0.736 | 0.752 | 0.371 | 0.188 | 2924.5 |
| motion_blur | 250 | 0.635 | 0.516 | 0.680 | 0.710 | 0.854 | 0.528 | 0.653 | 0.086 | 0.051 | 3840.1 |
| low_light_ir | 250 | 0.465 | 0.358 | 0.485 | 0.553 | 0.663 | 0.472 | 0.551 | 0.286 | 0.530 | 5484.3 |
| combined_worst | 250 | 0.566 | 0.470 | 0.476 | 0.753 | 0.793 | 0.672 | 0.727 | 0.229 | 0.291 | 6950.5 |
