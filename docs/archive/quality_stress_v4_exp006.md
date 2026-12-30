# Quality Stress Evaluation Report

- **Model:** `experiments/exp_006_yolo26n_v4_960/weights/best.pt`
- **Dataset:** `configs/dataset_v4.yaml` (split: `test`)
- **Config:** `imgsz=960`, `conf=0.001`, `eval_conf=0.25`

| Profile | Images | mAP50 | Person AP50 | Vehicle AP50 | Litter AP50 | Litter P | Litter R | Litter F1 | Small Litter R | Hard-Neg FPPI | Elapsed (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 250 | 0.252 | 0.251 | 0.506 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.064 | 3525.1 |
| compressed_480p | 250 | 0.235 | 0.210 | 0.495 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.032 | 4590.3 |
| motion_blur | 250 | 0.222 | 0.185 | 0.483 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.040 | 5665.8 |
| low_light_ir | 250 | 0.178 | 0.117 | 0.418 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.152 | 8844.5 |
| combined_worst | 250 | 0.206 | 0.164 | 0.455 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.060 | 11573.4 |
