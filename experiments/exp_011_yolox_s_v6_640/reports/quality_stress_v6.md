# Quality Stress Evaluation Report

- **Model:** `/Volumes/T7/hobbies/litter-edge-ml/experiments/exp_011_yolox_s_v6_640/weights/best.pth`
- **Dataset:** `/Volumes/T7/hobbies/litter-edge-ml/configs/dataset_v6.yaml` (split: `test`)
- **Config:** `imgsz=640`, `conf=0.001`, `eval_conf=0.25`

| Profile | Images | mAP50 | Person AP50 | Vehicle AP50 | Litter AP50 | Litter P | Litter R | Litter F1 | Small Litter R | Hard-Neg FPPI | Elapsed (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| clean | 300 | 0.471 | 0.370 | 0.595 | 0.447 | 0.621 | 0.395 | 0.483 | 0.329 | 0.221 | 14009.9 |
| compressed_480p | 300 | 0.440 | 0.338 | 0.556 | 0.426 | 0.630 | 0.363 | 0.461 | 0.267 | 0.291 | 15721.8 |
| motion_blur | 300 | 0.404 | 0.276 | 0.555 | 0.380 | 0.611 | 0.308 | 0.410 | 0.267 | 0.128 | 9939.9 |
| low_light_ir | 300 | 0.375 | 0.312 | 0.484 | 0.328 | 0.623 | 0.220 | 0.325 | 0.188 | 0.326 | 17963.3 |
| combined_worst | 300 | 0.431 | 0.305 | 0.569 | 0.419 | 0.614 | 0.367 | 0.459 | 0.274 | 0.198 | 21707.2 |
