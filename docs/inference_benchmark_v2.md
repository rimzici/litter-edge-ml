# Inference Tuning Benchmark Report

- **Data dir:** `/Volumes/T7/hobbies/litter-edge-ml/data/datasets/v2`
- **Device:** `mps`
- **NMS IoU:** `0.55`

## Weights: `/Volumes/T7/hobbies/litter-edge-ml/experiments/exp_002_yolo26n_v2_640/weights/best.pt`

| Mode | Images | Mean ms | FPS | mAP50 | Person P/R/AP50 | Vehicle P/R/AP50 | Litter P/R/AP50 |
|---|---:|---:|---:|---:|---|---|---|
| single640 | 661 | 14.48 | 69.04 | 0.760 | 0.745/0.808/0.819 | 0.711/0.812/0.840 | 0.746/0.570/0.621 |
| single960 | 661 | 18.94 | 52.80 | 0.747 | 0.651/0.798/0.798 | 0.646/0.847/0.824 | 0.696/0.587/0.619 |
| single1280 | 661 | 33.87 | 29.53 | 0.705 | 0.657/0.803/0.754 | 0.651/0.824/0.769 | 0.649/0.577/0.592 |
| tta960 | 661 | 54.55 | 18.33 | 0.773 | 0.617/0.857/0.824 | 0.601/0.894/0.848 | 0.670/0.632/0.647 |
| tiled2x2_640 | 302 | 39.37 | 25.40 | 0.572 | 0.455/0.556/0.459 | 0.467/0.778/0.696 | 0.536/0.641/0.561 |

### Mode `single640` Details

#### Litter Size Breakdown (`conf>=0.25`, 640px ref)

| Size | GT | TP | FN | Recall |
|---|---:|---:|---:|---:|
| small | 1699 | 669 | 1030 | 0.394 |
| medium | 3741 | 2277 | 1464 | 0.609 |
| large | 1157 | 812 | 345 | 0.702 |

#### Litter Confidence Operating Points

| Point | Conf | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| best_f1 | 0.20 | 0.700 | 0.609 | 0.651 |
| tier1_high_recall | 0.10 | 0.556 | 0.688 | 0.615 |
| tier2_high_precision | 0.20 | 0.700 | 0.609 | 0.651 |

### Mode `single960` Details

#### Litter Size Breakdown (`conf>=0.25`, 640px ref)

| Size | GT | TP | FN | Recall |
|---|---:|---:|---:|---:|
| small | 1699 | 699 | 1000 | 0.411 |
| medium | 3741 | 2387 | 1354 | 0.638 |
| large | 1157 | 789 | 368 | 0.682 |

#### Litter Confidence Operating Points

| Point | Conf | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| best_f1 | 0.25 | 0.696 | 0.587 | 0.637 |
| tier1_high_recall | 0.10 | 0.500 | 0.699 | 0.583 |
| tier2_high_precision | 0.30 | 0.737 | 0.559 | 0.636 |

### Mode `single1280` Details

#### Litter Size Breakdown (`conf>=0.25`, 640px ref)

| Size | GT | TP | FN | Recall |
|---|---:|---:|---:|---:|
| small | 1699 | 696 | 1003 | 0.410 |
| medium | 3741 | 2383 | 1358 | 0.637 |
| large | 1157 | 727 | 430 | 0.628 |

#### Litter Confidence Operating Points

| Point | Conf | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| best_f1 | 0.30 | 0.702 | 0.543 | 0.612 |
| tier1_high_recall | 0.10 | 0.435 | 0.688 | 0.533 |
| tier2_high_precision | 0.30 | 0.702 | 0.543 | 0.612 |

### Mode `tta960` Details

#### Litter Size Breakdown (`conf>=0.25`, 640px ref)

| Size | GT | TP | FN | Recall |
|---|---:|---:|---:|---:|
| small | 1699 | 749 | 950 | 0.441 |
| medium | 3741 | 2561 | 1180 | 0.685 |
| large | 1157 | 862 | 295 | 0.745 |

#### Litter Confidence Operating Points

| Point | Conf | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| best_f1 | 0.30 | 0.714 | 0.606 | 0.655 |
| tier1_high_recall | 0.10 | 0.462 | 0.737 | 0.568 |
| tier2_high_precision | 0.30 | 0.714 | 0.606 | 0.655 |

### Mode `tiled2x2_640` Details

#### Litter Size Breakdown (`conf>=0.25`, 640px ref)

| Size | GT | TP | FN | Recall |
|---|---:|---:|---:|---:|
| small | 871 | 547 | 324 | 0.628 |
| medium | 221 | 146 | 75 | 0.661 |
| large | 171 | 116 | 55 | 0.678 |

#### Litter Confidence Operating Points

| Point | Conf | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| best_f1 | 0.45 | 0.688 | 0.546 | 0.609 |
| tier1_high_recall | 0.10 | 0.353 | 0.723 | 0.474 |
| tier2_high_precision | 0.50 | 0.721 | 0.520 | 0.604 |

## Weights: `/Volumes/T7/hobbies/litter-edge-ml/experiments/exp_003_yolo26n_v2_960/weights/best.pt`

| Mode | Images | Mean ms | FPS | mAP50 | Person P/R/AP50 | Vehicle P/R/AP50 | Litter P/R/AP50 |
|---|---:|---:|---:|---:|---|---|---|
| single640 | 661 | 9.44 | 105.92 | 0.721 | 0.803/0.764/0.783 | 0.737/0.776/0.804 | 0.774/0.496/0.575 |
| single960 | 661 | 12.17 | 82.16 | 0.744 | 0.745/0.778/0.798 | 0.675/0.841/0.821 | 0.758/0.547/0.611 |
| single1280 | 661 | 18.77 | 53.28 | 0.737 | 0.729/0.793/0.805 | 0.634/0.847/0.796 | 0.740/0.561/0.609 |
| tta960 | 661 | 30.01 | 33.32 | 0.754 | 0.679/0.803/0.802 | 0.637/0.876/0.833 | 0.712/0.588/0.627 |
| tiled2x2_640 | 302 | 38.33 | 26.09 | 0.529 | 0.357/0.556/0.449 | 0.409/1.000/0.556 | 0.573/0.640/0.584 |

### Mode `single640` Details

#### Litter Size Breakdown (`conf>=0.25`, 640px ref)

| Size | GT | TP | FN | Recall |
|---|---:|---:|---:|---:|
| small | 1699 | 572 | 1127 | 0.337 |
| medium | 3741 | 1911 | 1830 | 0.511 |
| large | 1157 | 789 | 368 | 0.682 |

#### Litter Confidence Operating Points

| Point | Conf | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| best_f1 | 0.15 | 0.677 | 0.569 | 0.618 |
| tier1_high_recall | 0.10 | 0.598 | 0.621 | 0.609 |
| tier2_high_precision | 0.20 | 0.730 | 0.533 | 0.616 |

### Mode `single960` Details

#### Litter Size Breakdown (`conf>=0.25`, 640px ref)

| Size | GT | TP | FN | Recall |
|---|---:|---:|---:|---:|
| small | 1699 | 679 | 1020 | 0.400 |
| medium | 3741 | 2144 | 1597 | 0.573 |
| large | 1157 | 783 | 374 | 0.677 |

#### Litter Confidence Operating Points

| Point | Conf | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| best_f1 | 0.20 | 0.712 | 0.583 | 0.641 |
| tier1_high_recall | 0.10 | 0.580 | 0.664 | 0.619 |
| tier2_high_precision | 0.20 | 0.712 | 0.583 | 0.641 |

### Mode `single1280` Details

#### Litter Size Breakdown (`conf>=0.25`, 640px ref)

| Size | GT | TP | FN | Recall |
|---|---:|---:|---:|---:|
| small | 1699 | 727 | 972 | 0.428 |
| medium | 3741 | 2225 | 1516 | 0.595 |
| large | 1157 | 748 | 409 | 0.646 |

#### Litter Confidence Operating Points

| Point | Conf | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| best_f1 | 0.25 | 0.740 | 0.561 | 0.638 |
| tier1_high_recall | 0.10 | 0.536 | 0.670 | 0.595 |
| tier2_high_precision | 0.25 | 0.740 | 0.561 | 0.638 |

### Mode `tta960` Details

#### Litter Size Breakdown (`conf>=0.25`, 640px ref)

| Size | GT | TP | FN | Recall |
|---|---:|---:|---:|---:|
| small | 1699 | 726 | 973 | 0.427 |
| medium | 3741 | 2319 | 1422 | 0.620 |
| large | 1157 | 833 | 324 | 0.720 |

#### Litter Confidence Operating Points

| Point | Conf | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| best_f1 | 0.20 | 0.669 | 0.622 | 0.645 |
| tier1_high_recall | 0.10 | 0.522 | 0.698 | 0.597 |
| tier2_high_precision | 0.25 | 0.712 | 0.588 | 0.644 |

### Mode `tiled2x2_640` Details

#### Litter Size Breakdown (`conf>=0.25`, 640px ref)

| Size | GT | TP | FN | Recall |
|---|---:|---:|---:|---:|
| small | 871 | 548 | 323 | 0.629 |
| medium | 221 | 146 | 75 | 0.661 |
| large | 171 | 114 | 57 | 0.667 |

#### Litter Confidence Operating Points

| Point | Conf | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| best_f1 | 0.45 | 0.725 | 0.553 | 0.627 |
| tier1_high_recall | 0.10 | 0.405 | 0.716 | 0.517 |
| tier2_high_precision | 0.45 | 0.725 | 0.553 | 0.627 |
