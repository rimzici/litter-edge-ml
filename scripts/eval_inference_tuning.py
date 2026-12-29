"""Evaluate inference tuning modes (resolution, TTA, 2x2 tiling, conf sweeps) on a YOLO test split."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image

CLASS_NAMES: dict[int, str] = {0: "person", 1: "vehicle", 2: "litter"}

KNOWN_SOURCE_PREFIXES: tuple[str, ...] = (
    "uavvaste_zenodo",
    "uavvaste_hf",
    "plitterstreet",
    "taco_kaggle",
    "domestic_trash",
    "waste_detection_yolo",
    "garbage_detection_6cls",
    "garbage_dataset_plusyaml",
    "uci_no_garbage",
    "visdrone_det",
    "exdark_hf",
    "coco_val2017",
    "syn_ctx",
    "syn_env",
)

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
)

# Type aliases for clarity
BoxXYXY = tuple[float, float, float, float]
GTBox = tuple[int, float, float, float, float]
PredBox = tuple[int, float, float, float, float, float]


def compute_iou_xyxy(box_a: BoxXYXY, box_b: BoxXYXY) -> float:
    """Compute exact IoU for two (x1, y1, x2, y2) boxes; returns 0.0 if degenerate or disjoint."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    aw = ax2 - ax1
    ah = ay2 - ay1
    bw = bx2 - bx1
    bh = by2 - by1
    if aw <= 0.0 or ah <= 0.0 or bw <= 0.0 or bh <= 0.0:
        return 0.0

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = ix2 - ix1
    ih = iy2 - iy1
    if iw <= 0.0 or ih <= 0.0:
        return 0.0

    inter = iw * ih
    union = aw * ah + bw * bh - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def class_aware_nms_xyxy(
    dets: list[PredBox],
    iou_thresh: float = 0.55,
) -> list[PredBox]:
    """Apply per-class greedy NMS sorted descending by confidence."""
    if not dets:
        return []

    by_class: dict[int, list[PredBox]] = defaultdict(list)
    for det in dets:
        cls_id, x1, y1, x2, y2, _conf = det
        if x2 <= x1 or y2 <= y1:
            continue
        by_class[cls_id].append(det)

    kept_all: list[PredBox] = []
    for cls_id in sorted(by_class):
        candidates = sorted(by_class[cls_id], key=lambda d: d[5], reverse=True)
        kept_cls: list[PredBox] = []
        for cand in candidates:
            c_box = (cand[1], cand[2], cand[3], cand[4])
            if any(
                compute_iou_xyxy((k[1], k[2], k[3], k[4]), c_box) >= iou_thresh
                for k in kept_cls
            ):
                continue
            kept_cls.append(cand)
        kept_all.extend(kept_cls)

    kept_all.sort(key=lambda d: d[5], reverse=True)
    return kept_all


def _axis_tile_intervals(length: int, count: int, overlap: float) -> list[tuple[int, int]]:
    """Compute `count` overlapping [start, end) intervals covering [0, length]."""
    if count <= 1 or length <= 1:
        return [(0, length)]

    ov = max(0.0, min(overlap, 0.95))
    denom = 1.0 + (count - 1) * (1.0 - ov)
    tile_len = max(1, min(length, math.ceil(length / denom)))

    intervals: list[tuple[int, int]] = []
    step = tile_len * (1.0 - ov)
    for idx in range(count):
        if idx == count - 1:
            start = max(0, length - tile_len)
            end = length
        else:
            start = int(round(idx * step))
            start = max(0, min(start, length - 1))
            end = min(length, start + tile_len)
        intervals.append((start, end))
    return intervals


def generate_tiles(
    width: int,
    height: int,
    grid: tuple[int, int] = (2, 2),
    overlap: float = 0.20,
) -> list[tuple[int, int, int, int]]:
    """Generate overlapping (x1, y1, x2, y2) pixel crops covering [0, width] x [0, height]."""
    if width <= 0 or height <= 0:
        return []

    cols, rows = grid
    if cols <= 1 and rows <= 1:
        return [(0, 0, width, height)]

    cols = max(1, cols)
    rows = max(1, rows)
    x_intervals = _axis_tile_intervals(width, cols, overlap)
    y_intervals = _axis_tile_intervals(height, rows, overlap)

    tiles: list[tuple[int, int, int, int]] = []
    for y1, y2 in y_intervals:
        for x1, x2 in x_intervals:
            tiles.append((x1, y1, x2, y2))
    return tiles


def map_tile_boxes_to_global(
    dets: list[PredBox],
    tile: tuple[int, int, int, int],
    img_w: int,
    img_h: int,
) -> list[PredBox]:
    """Shift tile-local xyxy detections by (tx1, ty1) and clamp to [0, img_w] x [0, img_h]."""
    if img_w <= 0 or img_h <= 0:
        return []

    tx1, ty1, _tx2, _ty2 = tile
    mapped: list[PredBox] = []
    for cls_id, x1, y1, x2, y2, conf in dets:
        gx1 = max(0.0, min(float(img_w), x1 + tx1))
        gy1 = max(0.0, min(float(img_h), y1 + ty1))
        gx2 = max(0.0, min(float(img_w), x2 + tx1))
        gy2 = max(0.0, min(float(img_h), y2 + ty1))
        if gx2 <= gx1 or gy2 <= gy1:
            continue
        mapped.append((cls_id, gx1, gy1, gx2, gy2, conf))
    return mapped


def classify_box_size(w_px: float, h_px: float, ref_scale: float = 1.0) -> str:
    """Classify box into COCO-style 'small', 'medium', or 'large' after scaling."""
    scaled_w = max(0.0, w_px * ref_scale)
    scaled_h = max(0.0, h_px * ref_scale)
    area = scaled_w * scaled_h
    if area < 32.0 * 32.0:
        return "small"
    if area < 96.0 * 96.0:
        return "medium"
    return "large"


def _compute_pr_auc(tp_flags: list[int], fp_flags: list[int], num_gt: int) -> float:
    """Compute continuous precision-recall envelope AUC (all-point interpolation)."""
    if num_gt <= 0 or not tp_flags:
        return 0.0

    recalls: list[float] = []
    precisions: list[float] = []
    cum_tp = 0
    cum_fp = 0
    for tp_f, fp_f in zip(tp_flags, fp_flags):
        cum_tp += tp_f
        cum_fp += fp_f
        recalls.append(cum_tp / num_gt)
        precisions.append(cum_tp / (cum_tp + cum_fp))

    mrec = [0.0] + recalls + [1.0]
    mpre = [0.0] + precisions + [0.0]
    for i in range(len(mpre) - 2, -1, -1):
        if mpre[i] < mpre[i + 1]:
            mpre[i] = mpre[i + 1]

    ap = 0.0
    for i in range(1, len(mrec)):
        if mrec[i] != mrec[i - 1]:
            ap += (mrec[i] - mrec[i - 1]) * mpre[i]
    return ap


def match_detections_for_ap(
    gt_by_img: dict[str, list[GTBox]],
    preds_by_img: dict[str, list[PredBox]],
    iou_thresh: float = 0.50,
    conf_thresh: float = 0.0,
) -> dict[int, dict[str, float]]:
    """Greedy score-descending matching per class returning tp, fp, fn, precision, recall, f1, ap50."""
    class_ids: set[int] = set(CLASS_NAMES.keys())
    gt_per_cls_img: dict[int, dict[str, list[BoxXYXY]]] = defaultdict(lambda: defaultdict(list))
    gt_counts: dict[int, int] = defaultdict(int)

    for img_id, boxes in gt_by_img.items():
        for cls_id, x1, y1, x2, y2 in boxes:
            class_ids.add(cls_id)
            gt_per_cls_img[cls_id][img_id].append((x1, y1, x2, y2))
            gt_counts[cls_id] += 1

    preds_per_cls: dict[int, list[tuple[str, BoxXYXY, float]]] = defaultdict(list)
    for img_id, dets in preds_by_img.items():
        for cls_id, x1, y1, x2, y2, conf in dets:
            class_ids.add(cls_id)
            if conf >= conf_thresh:
                preds_per_cls[cls_id].append((img_id, (x1, y1, x2, y2), conf))

    results: dict[int, dict[str, float]] = {}
    for cls_id in sorted(class_ids):
        num_gt = gt_counts[cls_id]
        cls_preds = sorted(
            preds_per_cls[cls_id],
            key=lambda item: (-item[2], item[0], item[1]),
        )

        matched: dict[str, list[bool]] = {
            img_id: [False] * len(boxes)
            for img_id, boxes in gt_per_cls_img[cls_id].items()
        }

        tp_flags: list[int] = []
        fp_flags: list[int] = []
        for img_id, pred_box, _conf in cls_preds:
            gt_boxes = gt_per_cls_img[cls_id].get(img_id, [])
            best_iou = 0.0
            best_idx = -1
            for idx, gt_box in enumerate(gt_boxes):
                if matched[img_id][idx]:
                    continue
                iou = compute_iou_xyxy(pred_box, gt_box)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = idx

            if best_idx >= 0 and best_iou >= iou_thresh:
                matched[img_id][best_idx] = True
                tp_flags.append(1)
                fp_flags.append(0)
            else:
                tp_flags.append(0)
                fp_flags.append(1)

        tp = sum(tp_flags)
        fp = sum(fp_flags)
        fn = num_gt - tp
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / num_gt if num_gt > 0 else 0.0
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if (precision + recall) > 0.0
            else 0.0
        )
        ap50 = _compute_pr_auc(tp_flags, fp_flags, num_gt)

        results[cls_id] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "ap50": ap50,
        }

    return results


def sweep_confidence_thresholds(
    gt_by_img: dict[str, list[GTBox]],
    preds_by_img: dict[str, list[PredBox]],
    thresholds: list[float] | None = None,
    iou_thresh: float = 0.50,
) -> dict[int, dict[str, object]]:
    """Sweep confidence thresholds and identify best_f1, tier1_high_recall, and tier2_high_precision."""
    if thresholds is None:
        thresholds = [round(0.10 + 0.05 * i, 2) for i in range(15)]

    class_ids: set[int] = set(CLASS_NAMES.keys())
    for boxes in gt_by_img.values():
        for box in boxes:
            class_ids.add(box[0])
    for dets in preds_by_img.values():
        for det in dets:
            class_ids.add(det[0])

    curves: dict[int, list[dict[str, float]]] = {cid: [] for cid in sorted(class_ids)}

    for conf_t in thresholds:
        metrics = match_detections_for_ap(
            gt_by_img,
            preds_by_img,
            iou_thresh=iou_thresh,
            conf_thresh=conf_t,
        )
        for cid in sorted(class_ids):
            m = metrics[cid]
            curves[cid].append(
                {
                    "conf": float(conf_t),
                    "tp": m["tp"],
                    "fp": m["fp"],
                    "fn": m["fn"],
                    "precision": m["precision"],
                    "recall": m["recall"],
                    "f1": m["f1"],
                }
            )

    summary: dict[int, dict[str, object]] = {}
    for cid, curve in curves.items():
        if not curve:
            empty_entry: dict[str, float] = {
                "conf": 0.0,
                "tp": 0,
                "fp": 0,
                "fn": 0,
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
            }
            summary[cid] = {
                "curve": curve,
                "best_f1": empty_entry,
                "tier1_high_recall": empty_entry,
                "tier2_high_precision": empty_entry,
            }
            continue

        best_f1 = max(curve, key=lambda e: (e["f1"], e["precision"], -e["conf"]))

        t1_candidates = [e for e in curve if e["precision"] >= 0.35]
        if t1_candidates:
            tier1 = max(
                t1_candidates,
                key=lambda e: (e["recall"], e["f1"], e["precision"], -e["conf"]),
            )
        else:
            tier1 = best_f1

        t2_candidates = [e for e in curve if e["precision"] >= 0.70]
        if t2_candidates:
            tier2 = max(
                t2_candidates,
                key=lambda e: (e["f1"], e["precision"], e["recall"], e["conf"]),
            )
        else:
            pos_tp = [e for e in curve if e["tp"] > 0]
            if pos_tp:
                tier2 = max(pos_tp, key=lambda e: (e["precision"], e["f1"], e["conf"]))
            else:
                tier2 = best_f1

        summary[cid] = {
            "curve": curve,
            "best_f1": best_f1,
            "tier1_high_recall": tier1,
            "tier2_high_precision": tier2,
        }

    return summary


def extract_source_from_stem(stem: str) -> str:
    """Map an image filename stem to its canonical dataset source prefix or 'other'."""
    for prefix in KNOWN_SOURCE_PREFIXES:
        if stem == prefix or stem.startswith(prefix + "_") or stem.startswith(prefix):
            return prefix
    return "other"


def evaluate_size_breakdown_for_class(
    gt_by_img: dict[str, list[GTBox]],
    preds_by_img: dict[str, list[PredBox]],
    target_cls: int = 2,
    ref_dim: int = 640,
    img_sizes: dict[str, tuple[int, int]] | None = None,
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.50,
) -> dict[str, dict[str, float]]:
    """Compute gt_count, tp, fn, and recall across small/medium/large buckets for target_cls."""
    buckets: dict[str, dict[str, float]] = {
        "small": {"gt_count": 0, "tp": 0, "fn": 0, "recall": 0.0},
        "medium": {"gt_count": 0, "tp": 0, "fn": 0, "recall": 0.0},
        "large": {"gt_count": 0, "tp": 0, "fn": 0, "recall": 0.0},
    }

    for img_id, gt_boxes in gt_by_img.items():
        cls_gt = [(x1, y1, x2, y2) for cid, x1, y1, x2, y2 in gt_boxes if cid == target_cls]
        if not cls_gt:
            continue

        ref_scale = 1.0
        if img_sizes is not None and img_id in img_sizes:
            img_w, img_h = img_sizes[img_id]
            max_dim = max(img_w, img_h)
            if max_dim > 0:
                ref_scale = ref_dim / max_dim

        cls_preds = sorted(
            [
                ((x1, y1, x2, y2), conf)
                for cid, x1, y1, x2, y2, conf in preds_by_img.get(img_id, [])
                if cid == target_cls and conf >= conf_thresh
            ],
            key=lambda item: item[1],
            reverse=True,
        )

        matched = [False] * len(cls_gt)
        for pred_box, _conf in cls_preds:
            best_iou = 0.0
            best_idx = -1
            for idx, gt_box in enumerate(cls_gt):
                if matched[idx]:
                    continue
                iou = compute_iou_xyxy(pred_box, gt_box)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = idx
            if best_idx >= 0 and best_iou >= iou_thresh:
                matched[best_idx] = True

        for idx, (x1, y1, x2, y2) in enumerate(cls_gt):
            bucket = classify_box_size(x2 - x1, y2 - y1, ref_scale=ref_scale)
            buckets[bucket]["gt_count"] += 1
            if matched[idx]:
                buckets[bucket]["tp"] += 1
            else:
                buckets[bucket]["fn"] += 1

    for stats in buckets.values():
        gt_count = stats["gt_count"]
        stats["recall"] = stats["tp"] / gt_count if gt_count > 0 else 0.0

    return buckets


def evaluate_per_source_metrics(
    gt_by_img: dict[str, list[GTBox]],
    preds_by_img: dict[str, list[PredBox]],
    iou_thresh: float = 0.50,
    conf_thresh: float = 0.25,
) -> dict[str, dict[int, dict[str, float]]]:
    """Group images by source prefix and compute per-class detection metrics."""
    all_img_ids = sorted(set(gt_by_img.keys()) | set(preds_by_img.keys()))
    grouped_ids: dict[str, list[str]] = defaultdict(list)
    for img_id in all_img_ids:
        grouped_ids[extract_source_from_stem(img_id)].append(img_id)

    per_source: dict[str, dict[int, dict[str, float]]] = {}
    for source in sorted(grouped_ids):
        ids = grouped_ids[source]
        sub_gt = {img_id: gt_by_img.get(img_id, []) for img_id in ids}
        sub_preds = {img_id: preds_by_img.get(img_id, []) for img_id in ids}
        per_source[source] = match_detections_for_ap(
            sub_gt,
            sub_preds,
            iou_thresh=iou_thresh,
            conf_thresh=conf_thresh,
        )
    return per_source


def _load_test_dataset(
    data_dir: Path,
    max_images: int | None = None,
) -> tuple[list[tuple[str, Path, int, int]], dict[str, list[GTBox]], dict[str, tuple[int, int]]]:
    """Load test image paths, dimensions, and pixel-space GT boxes from YOLO format labels."""
    images_dir = data_dir / "images" / "test"
    labels_dir = data_dir / "labels" / "test"
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Test images directory not found: {images_dir}")

    image_paths = sorted(
        p for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if max_images is not None and max_images > 0:
        image_paths = image_paths[:max_images]

    records: list[tuple[str, Path, int, int]] = []
    gt_by_img: dict[str, list[GTBox]] = {}
    img_sizes: dict[str, tuple[int, int]] = {}

    for img_path in image_paths:
        stem = img_path.stem
        with Image.open(img_path) as im:
            w, h = im.size
        records.append((stem, img_path, w, h))
        img_sizes[stem] = (w, h)

        gt_boxes: list[GTBox] = []
        label_path = labels_dir / f"{stem}.txt"
        if label_path.is_file():
            for raw_line in label_path.read_text(encoding="utf-8").splitlines():
                parts = raw_line.strip().split()
                if len(parts) < 5:
                    continue
                cls_id = int(float(parts[0]))
                cx = float(parts[1]) * w
                cy = float(parts[2]) * h
                bw = float(parts[3]) * w
                bh = float(parts[4]) * h
                x1 = max(0.0, cx - bw / 2.0)
                y1 = max(0.0, cy - bh / 2.0)
                x2 = min(float(w), cx + bw / 2.0)
                y2 = min(float(h), cy + bh / 2.0)
                if x2 > x1 and y2 > y1:
                    gt_boxes.append((cls_id, x1, y1, x2, y2))
        gt_by_img[stem] = gt_boxes

    return records, gt_by_img, img_sizes


def _extract_yolo_preds(result: Any) -> list[PredBox]:
    """Convert a single Ultralytics Results object to a list of PredBox tuples."""
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []

    xyxy_list = boxes.xyxy.cpu().tolist()
    conf_list = boxes.conf.cpu().tolist()
    cls_list = boxes.cls.cpu().tolist()
    preds: list[PredBox] = []
    for (x1, y1, x2, y2), conf, cls_val in zip(xyxy_list, conf_list, cls_list):
        if x2 > x1 and y2 > y1:
            preds.append((int(cls_val), float(x1), float(y1), float(x2), float(y2), float(conf)))
    return preds


def _parse_single_imgsz(mode: str) -> int | None:
    """Return imgsz for modes like 'single640', 'single960', 'single1280', else None."""
    if mode.startswith("single") and mode[6:].isdigit():
        return int(mode[6:])
    return None


def _select_tiled_records(
    records: list[tuple[str, Path, int, int]],
    tile_sources: set[str],
    max_images: int | None,
) -> list[tuple[str, Path, int, int]]:
    """Select records for tiled2x2_640, falling back to all records if no source matches."""
    if max_images is not None or not tile_sources or "all" in tile_sources or "*" in tile_sources:
        return records
    subset = [
        r
        for r in records
        if extract_source_from_stem(r[0]) in tile_sources
        or any(r[0] == src or r[0].startswith(src + "_") for src in tile_sources)
    ]
    return subset if subset else records


def _predict_one_compat(
    model: Any,
    rgb_img: Image.Image,
    *,
    imgsz: int,
    conf: float,
    device: str,
    augment: bool = False,
) -> list[PredBox]:
    from scripts.detectors.base import BaseDetector

    if isinstance(model, BaseDetector):
        return model.predict_one(rgb_img, imgsz=imgsz, conf=conf, iou=None, augment=augment)
    kwargs: dict[str, Any] = {
        "imgsz": imgsz,
        "conf": conf,
        "device": device,
        "verbose": False,
    }
    if augment:
        kwargs["augment"] = True
    res = model.predict(rgb_img, **kwargs)
    return _extract_yolo_preds(res[0])


def _run_mode_on_weights(
    model: Any,
    mode: str,
    records: list[tuple[str, Path, int, int]],
    gt_by_img: dict[str, list[GTBox]],
    img_sizes: dict[str, tuple[int, int]],
    device: str,
    tile_sources: set[str],
    max_images: int | None,
    iou_nms: float,
) -> dict[str, Any]:
    """Run one inference mode across test records and compute full evaluation summaries."""
    selected_records = (
        _select_tiled_records(records, tile_sources, max_images)
        if mode == "tiled2x2_640"
        else records
    )

    preds_by_img: dict[str, list[PredBox]] = {}
    latencies_ms: list[float] = []

    single_dim = _parse_single_imgsz(mode)

    for stem, img_path, img_w, img_h in selected_records:
        with Image.open(img_path) as im:
            rgb_img = im.convert("RGB")

        t0 = time.perf_counter()
        try:
            if single_dim is not None:
                preds = _predict_one_compat(
                    model, rgb_img, imgsz=single_dim, conf=0.05, device=device
                )
            elif mode == "tta960":
                preds = _predict_one_compat(
                    model, rgb_img, imgsz=960, conf=0.05, device=device, augment=True
                )
            elif mode == "tiled2x2_640":
                merged_dets = list(
                    _predict_one_compat(
                        model, rgb_img, imgsz=640, conf=0.05, device=device
                    )
                )
                tiles = generate_tiles(img_w, img_h, grid=(2, 2), overlap=0.20)
                for tile in tiles:
                    crop = rgb_img.crop(tile)
                    tile_dets = _predict_one_compat(
                        model, crop, imgsz=640, conf=0.05, device=device
                    )
                    merged_dets.extend(map_tile_boxes_to_global(tile_dets, tile, img_w, img_h))
                preds = class_aware_nms_xyxy(merged_dets, iou_thresh=iou_nms)
            else:
                return {"status": "unsupported", "reason": f"Unknown mode: {mode}"}
        except Exception as exc:  # noqa: BLE001
            if mode == "tta960":
                print(f"[WARN] Mode '{mode}' unsupported on this model/runtime: {exc}")
                return {"status": "unsupported", "reason": str(exc)}
            raise

        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        preds_by_img[stem] = preds

    eval_ids = {r[0] for r in selected_records}
    sub_gt = {k: gt_by_img[k] for k in eval_ids}
    sub_sizes = {k: img_sizes[k] for k in eval_ids}

    ap_metrics = match_detections_for_ap(sub_gt, preds_by_img, iou_thresh=0.50, conf_thresh=0.05)
    at_025 = match_detections_for_ap(sub_gt, preds_by_img, iou_thresh=0.50, conf_thresh=0.25)
    overall: dict[str, dict[str, float]] = {}
    for cid in sorted(ap_metrics):
        name = CLASS_NAMES.get(cid, str(cid))
        overall[name] = {
            **at_025[cid],
            "ap50": ap_metrics[cid]["ap50"],
        }

    mean_ap50 = (
        sum(overall[CLASS_NAMES[c]]["ap50"] for c in sorted(CLASS_NAMES) if CLASS_NAMES[c] in overall)
        / len(CLASS_NAMES)
    )
    per_source_raw = evaluate_per_source_metrics(
        sub_gt, preds_by_img, iou_thresh=0.50, conf_thresh=0.25
    )
    per_source_ap = evaluate_per_source_metrics(
        sub_gt, preds_by_img, iou_thresh=0.50, conf_thresh=0.05
    )
    per_source: dict[str, dict[str, dict[str, float]]] = {}
    for src, cls_map in per_source_raw.items():
        per_source[src] = {}
        for cid, m in cls_map.items():
            cname = CLASS_NAMES.get(cid, str(cid))
            per_source[src][cname] = {**m, "ap50": per_source_ap[src][cid]["ap50"]}

    litter_sizes = evaluate_size_breakdown_for_class(
        sub_gt,
        preds_by_img,
        target_cls=2,
        ref_dim=640,
        img_sizes=sub_sizes,
        conf_thresh=0.25,
        iou_thresh=0.50,
    )
    sweep_raw = sweep_confidence_thresholds(sub_gt, preds_by_img, iou_thresh=0.50)
    sweep = {
        CLASS_NAMES.get(cid, str(cid)): data
        for cid, data in sweep_raw.items()
    }

    mean_ms = sum(latencies_ms) / len(latencies_ms) if latencies_ms else 0.0
    fps = 1000.0 / mean_ms if mean_ms > 0.0 else 0.0

    return {
        "status": "ok",
        "num_images": len(selected_records),
        "latency": {"mean_ms": round(mean_ms, 2), "fps": round(fps, 2)},
        "mean_ap50": mean_ap50,
        "overall": overall,
        "per_source": per_source,
        "litter_size_breakdown": litter_sizes,
        "confidence_sweep": sweep,
    }


def _format_markdown_report(report: dict[str, Any]) -> str:
    """Format benchmark results into a concise Markdown report."""
    lines: list[str] = [
        "# Inference Tuning Benchmark Report",
        "",
        f"- **Data dir:** `{report['data_dir']}`",
        f"- **Device:** `{report['device']}`",
        f"- **NMS IoU:** `{report['iou_nms']}`",
        "",
    ]

    for weights_path, modes_map in report["results"].items():
        lines.append(f"## Weights: `{weights_path}`")
        lines.append("")
        lines.append(
            "| Mode | Images | Mean ms | FPS | mAP50 | Person P/R/AP50 | Vehicle P/R/AP50 | Litter P/R/AP50 |"
        )
        lines.append("|---|---:|---:|---:|---:|---|---|---|")

        for mode, res in modes_map.items():
            if res.get("status") != "ok":
                lines.append(
                    f"| {mode} | - | - | - | - | {res.get('status')} | - | {res.get('reason', '')} |"
                )
                continue

            ov = res["overall"]
            p_str = f"{ov['person']['precision']:.3f}/{ov['person']['recall']:.3f}/{ov['person']['ap50']:.3f}"
            v_str = f"{ov['vehicle']['precision']:.3f}/{ov['vehicle']['recall']:.3f}/{ov['vehicle']['ap50']:.3f}"
            l_str = f"{ov['litter']['precision']:.3f}/{ov['litter']['recall']:.3f}/{ov['litter']['ap50']:.3f}"
            lines.append(
                f"| {mode} | {res['num_images']} | {res['latency']['mean_ms']:.2f} | "
                f"{res['latency']['fps']:.2f} | {res['mean_ap50']:.3f} | {p_str} | {v_str} | {l_str} |"
            )

        lines.append("")
        for mode, res in modes_map.items():
            if res.get("status") != "ok":
                continue
            lines.append(f"### Mode `{mode}` Details")
            lines.append("")
            lines.append("#### Litter Size Breakdown (`conf>=0.25`, 640px ref)")
            lines.append("")
            lines.append("| Size | GT | TP | FN | Recall |")
            lines.append("|---|---:|---:|---:|---:|")
            for sz in ("small", "medium", "large"):
                s = res["litter_size_breakdown"][sz]
                lines.append(
                    f"| {sz} | {int(s['gt_count'])} | {int(s['tp'])} | {int(s['fn'])} | {s['recall']:.3f} |"
                )
            lines.append("")

            lines.append("#### Litter Confidence Operating Points")
            lines.append("")
            lines.append("| Point | Conf | Precision | Recall | F1 |")
            lines.append("|---|---:|---:|---:|---:|")
            lsweep = res["confidence_sweep"]["litter"]
            for key in ("best_f1", "tier1_high_recall", "tier2_high_precision"):
                pt = lsweep[key]
                lines.append(
                    f"| {key} | {pt['conf']:.2f} | {pt['precision']:.3f} | {pt['recall']:.3f} | {pt['f1']:.3f} |"
                )
            lines.append("")

    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Benchmark inference resolutions, TTA, 2x2 tiling, and confidence sweeps."
    )
    parser.add_argument("--weights", nargs="+", required=True, help="One or more .pt model paths.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Dataset root containing images/test and labels/test.",
    )
    parser.add_argument("--device", default="mps", help="Inference device (default: mps).")
    parser.add_argument(
        "--backend",
        default="auto",
        help="Detector backend (auto, ultralytics, onnx, rfdetr, or custom registered).",
    )
    parser.add_argument(
        "--modes",
        default="single640,single960,single1280,tta960,tiled2x2_640",
        help="Comma-separated inference modes.",
    )
    parser.add_argument(
        "--tile-sources",
        default="plitterstreet,uavvaste_zenodo,taco_kaggle",
        help="Comma-separated source prefixes for tiled2x2_640 mode.",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Optional cap on number of test images evaluated.",
    )
    parser.add_argument(
        "--iou-nms",
        type=float,
        default=0.55,
        help="IoU threshold for class-aware NMS in tiled mode (default: 0.55).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=Path(
            "/Volumes/T7/hobbies/litter-edge-ml/experiments/exp_003_yolo26n_v2_960/inference_benchmark.json"
        ),
        help="Output JSON report path.",
    )
    parser.add_argument(
        "--md-out",
        type=Path,
        default=Path("/Volumes/T7/hobbies/litter-edge-ml/docs/inference_benchmark_v2.md"),
        help="Output Markdown report path.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    from scripts.detectors import create_detector

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    tile_sources = {s.strip() for s in args.tile_sources.split(",") if s.strip()}

    records, gt_by_img, img_sizes = _load_test_dataset(args.data_dir, max_images=args.max_images)

    results_by_weights: dict[str, dict[str, Any]] = {}
    for w_path in args.weights:
        model = create_detector(w_path, backend=args.backend, device=args.device)
        mode_results: dict[str, Any] = {}
        for mode in modes:
            mode_results[mode] = _run_mode_on_weights(
                model=model,
                mode=mode,
                records=records,
                gt_by_img=gt_by_img,
                img_sizes=img_sizes,
                device=args.device,
                tile_sources=tile_sources,
                max_images=args.max_images,
                iou_nms=args.iou_nms,
            )
        results_by_weights[str(w_path)] = mode_results

    report: dict[str, Any] = {
        "data_dir": str(args.data_dir),
        "device": args.device,
        "modes": modes,
        "tile_sources": sorted(tile_sources),
        "iou_nms": args.iou_nms,
        "results": results_by_weights,
    }

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.write_text(_format_markdown_report(report), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
