# Quality Stress Evaluation Report

- **Model:** `experiments/exp_008_rfdetr_nano_v6/weights/best.pth`
- **Dataset:** `configs/dataset_v6.yaml` (split: `test`)
- **Config:** `imgsz=384`, `conf=0.001`, `eval_conf=0.25`

| Profile | Images | mAP50 | Person AP50 | Vehicle AP50 | Litter AP50 | Litter P | Litter R | Litter F1 | Small Litter R | Hard-Neg FPPI | Elapsed (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 300 | 0.661 | 0.594 | 0.862 | 0.528 | 0.519 | 0.574 | 0.545 | 0.412 | 0.651 | 9466.1 |
| compressed_480p | 300 | 0.666 | 0.610 | 0.879 | 0.510 | 0.510 | 0.554 | 0.531 | 0.386 | 0.767 | 9679.8 |
| motion_blur | 300 | 0.591 | 0.511 | 0.846 | 0.416 | 0.558 | 0.417 | 0.478 | 0.288 | 0.419 | 8377.5 |
| low_light_ir | 300 | 0.588 | 0.570 | 0.813 | 0.381 | 0.532 | 0.390 | 0.450 | 0.232 | 0.663 | 14268.1 |
| combined_worst | 300 | 0.634 | 0.553 | 0.865 | 0.484 | 0.538 | 0.517 | 0.527 | 0.365 | 0.814 | 16478.1 |
