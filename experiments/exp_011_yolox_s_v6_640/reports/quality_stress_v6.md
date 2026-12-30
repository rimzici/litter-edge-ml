# Quality Stress Evaluation Report

- **Model:** `/Volumes/T7/hobbies/litter-edge-ml/experiments/exp_011_yolox_s_v6_640/weights/best.pth`
- **Dataset:** `/Volumes/T7/hobbies/litter-edge-ml/configs/dataset_v6.yaml` (split: `test`)
- **Config:** `imgsz=640`, `conf=0.001`, `eval_conf=0.25`

| Profile | Images | mAP50 | Person AP50 | Vehicle AP50 | Litter AP50 | Litter P | Litter R | Litter F1 | Small Litter R | Hard-Neg FPPI | Elapsed (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 300 | 0.480 | 0.386 | 0.611 | 0.443 | 0.615 | 0.397 | 0.483 | 0.306 | 0.186 | 24388.2 |
| compressed_480p | 300 | 0.440 | 0.354 | 0.542 | 0.423 | 0.618 | 0.367 | 0.460 | 0.256 | 0.267 | 26144.1 |
| motion_blur | 300 | 0.407 | 0.291 | 0.555 | 0.374 | 0.608 | 0.297 | 0.399 | 0.254 | 0.174 | 20374.5 |
| low_light_ir | 300 | 0.388 | 0.339 | 0.503 | 0.322 | 0.640 | 0.208 | 0.313 | 0.171 | 0.360 | 31778.2 |
| combined_worst | 300 | 0.430 | 0.307 | 0.568 | 0.415 | 0.606 | 0.370 | 0.459 | 0.265 | 0.221 | 33391.5 |
