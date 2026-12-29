"""Build Dataset v4: multi-source litter + BDD100K/VisDrone/ExDark/COCO PV +
cached large-teacher (yolo26x.pt) auto-labeling + hard-negative/contamination
filtering + train-only native-resolution crops + train-only synthetic augmentations.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import random
import sys
from typing import Callable, Iterable

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_dataset_v1 import (  # noqa: E402
    BBox5,
    CLASS_NAMES,
    COCO_PERSON_IDS,
    COCO_VEHICLE_IDS,
    Det6,
    _balanced_sample_uci_pv,
    _compute_sha256,
    _extract_coco_detections,
    _is_valid_box_coords,
    _load_transposed_rgb,
    _sanitize_stem,
    _write_dataset_yaml,
    compute_dhash,
    compute_iou_xywh,
    format_yolo_label,
    greedy_nms,
    hamming_distance,
)
from scripts.build_dataset_v2 import (  # noqa: E402
    ALLOWED_IMAGE_EXTS,
    V2Record,
    _build_record_from_image,
    _compute_litter_size_buckets,
    _dhash_band_specs,
    _export_splits_v2,
    _index_images_for_coco,
    _iter_images_recursive,
    _load_coco_or_yolo_source,
    _load_plitterstreet,
    _load_uci_no_garbage,
    _load_yolo_source,
    _plitter_frame_sort_key,
    _resolve_coco_image_path,
    canonical_base_stem,
    extract_plitter_clip_key,
    parse_coco_annotations,
    parse_yolo_or_polygon_label,
    stratified_group_split_v2,
    verify_no_leakage_v2,
)
from scripts.build_dataset_v3 import (  # noqa: E402
    _extract_train_cutouts,
    _load_coco_val2017,
    _load_exdark_hf,
    _load_uavvaste_hf,
    _load_visdrone_det,
)
from scripts.generate_synthetic_litter import generate_synthetic_train_split  # noqa: E402

logger = logging.getLogger(__name__)

SOURCE_PRIORITY_V4: list[str] = [
    "uavvaste_hf",
    "plitterstreet",
    "plastopol",
    "taco_kaggle",
    "domestic_trash",
    "waste_detection_yolo",
    "garbage_dataset_plusyaml",
    "garbage_detection_6cls",
    "bdd100k_hf",
    "visdrone_det",
    "exdark_hf",
    "coco_val2017",
    "uci_no_garbage",
]

BDD100K_PV_MAP: dict[int, int] = {0: 0, 1: 1, 2: 1, 3: 1}
HUMAN_GT_PV_SOURCES_V4: set[str] = {
    "bdd100k_hf",
    "visdrone_det",
    "exdark_hf",
    "coco_val2017",
}

DEFAULT_TEACHER_MODEL = "/Volumes/T7/hobbies/litter-edge-ml/models/yolo26x.pt"
DEFAULT_TEACHER_CACHE_DIR = (
    "/Volumes/T7/hobbies/litter-edge-ml/data/cache/teacher_yolo26x"
)

PredictorFn = Callable[[list[Path], int, float, str], list[list[BBox5]]]


def extract_bdd100k_clip_key(stem: str) -> str:
    """Return normalized lowercase clip key from a BDD100K filename stem."""
    return stem.split("__")[0].strip().lower()


def _compute_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def build_teacher_cache_key(
    image_md5: str,
    teacher_name: str,
    imgsz: int,
    conf: float,
) -> str:
    """Return deterministic SHA-1 cache key for teacher predictions."""
    payload = (
        f"{image_md5.strip().lower()}|{teacher_name.strip()}|"
        f"{int(imgsz)}|{round(float(conf), 4):.4f}"
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def load_teacher_cache(cache_dir: Path, key: str) -> list[BBox5] | None:
    """Load cached COCO-remapped [cls, cx, cy, w, h] boxes or None on miss/corrupt."""
    path = cache_dir / f"{key}.json"
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None

    if not isinstance(raw, list):
        return None

    boxes: list[BBox5] = []
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 5:
            return None
        cls_raw, cx_raw, cy_raw, w_raw, h_raw = item
        if isinstance(cls_raw, bool) or not isinstance(cls_raw, int):
            return None
        if cls_raw not in (0, 1):
            return None
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in (cx_raw, cy_raw, w_raw, h_raw)):
            return None
        cx, cy, w, h = float(cx_raw), float(cy_raw), float(w_raw), float(h_raw)
        if not _is_valid_box_coords(cx, cy, w, h):
            return None
        boxes.append((cls_raw, cx, cy, w, h))
    return boxes


def save_teacher_cache(cache_dir: Path, key: str, boxes: list[BBox5]) -> Path:
    """Atomically write cached teacher predictions to cache_dir/key.json."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / f"{key}.json"
    tmp_path = cache_dir / f".{key}.{os.getpid()}.tmp"
    payload = [[int(c), float(cx), float(cy), float(w), float(h)] for c, cx, cy, w, h in boxes]
    tmp_path.write_text(json.dumps(payload), encoding="utf-8")
    tmp_path.replace(target)
    return target


def _filter_valid_pv_boxes(raw_boxes: Iterable[BBox5]) -> tuple[list[BBox5], int]:
    valid: list[BBox5] = []
    dropped_invalid = 0
    for box in raw_boxes:
        if len(box) != 5:
            dropped_invalid += 1
            continue
        cls_id, cx, cy, w, h = box
        if isinstance(cls_id, bool) or not isinstance(cls_id, int) or cls_id not in (0, 1):
            dropped_invalid += 1
            continue
        if not _is_valid_box_coords(float(cx), float(cy), float(w), float(h)):
            dropped_invalid += 1
            continue
        valid.append((cls_id, float(cx), float(cy), float(w), float(h)))
    return valid, dropped_invalid


def _apply_nms_and_litter_filter(
    existing_boxes: list[BBox5],
    raw_pv_boxes: list[BBox5],
    nms_iou: float = 0.65,
    litter_iou: float = 0.50,
) -> tuple[list[BBox5], dict[str, int]]:
    stats = {
        "kept_person": 0,
        "kept_vehicle": 0,
        "dropped_nms": 0,
        "dropped_litter_overlap": 0,
        "dropped_invalid": 0,
    }
    valid_pv, dropped_invalid = _filter_valid_pv_boxes(raw_pv_boxes)
    stats["dropped_invalid"] = dropped_invalid

    dets_with_order: list[Det6] = [
        (cls_id, cx, cy, w, h, 1.0 - idx * 1e-6)
        for idx, (cls_id, cx, cy, w, h) in enumerate(valid_pv)
    ]
    nms_kept = greedy_nms(dets_with_order, iou_thresh=nms_iou)
    stats["dropped_nms"] = len(valid_pv) - len(nms_kept)

    litter_coords = [(cx, cy, w, h) for c, cx, cy, w, h in existing_boxes if c == 2]
    kept_pv: list[BBox5] = []
    for cls_id, cx, cy, w, h, _ in nms_kept:
        if any(compute_iou_xywh((cx, cy, w, h), lb) >= litter_iou for lb in litter_coords):
            stats["dropped_litter_overlap"] += 1
            continue
        kept_pv.append((cls_id, cx, cy, w, h))
        if cls_id == 0:
            stats["kept_person"] += 1
        else:
            stats["kept_vehicle"] += 1

    return list(existing_boxes) + kept_pv, stats


def _make_yolo_pv_predictor(model_path: Path) -> PredictorFn:
    from ultralytics import YOLO

    model = YOLO(str(model_path))

    def _predict(
        paths: list[Path], imgsz: int, conf: float, device: str
    ) -> list[list[BBox5]]:
        imgs: list[Image.Image] = []
        try:
            for path in paths:
                imgs.append(_load_transposed_rgb(path))
            results = model.predict(
                imgs,
                conf=conf,
                imgsz=imgsz,
                verbose=False,
                device=device,
            )
        finally:
            for im in imgs:
                im.close()

        out: list[list[BBox5]] = []
        for res in results:
            dets = _extract_coco_detections(res)
            pv_scored: list[tuple[float, BBox5]] = []
            for coco_cls, cx, cy, w, h, score in dets:
                if not math.isfinite(score) or score < conf:
                    continue
                if coco_cls in COCO_PERSON_IDS:
                    u_cls = 0
                elif coco_cls in COCO_VEHICLE_IDS:
                    u_cls = 1
                else:
                    continue
                if _is_valid_box_coords(cx, cy, w, h):
                    pv_scored.append((score, (u_cls, cx, cy, w, h)))
            pv_scored.sort(key=lambda item: item[0], reverse=True)
            out.append([box for _, box in pv_scored])
        return out

    return _predict


def _should_autolabel_record(rec: V2Record) -> bool:
    explicit = getattr(rec, "needs_autolabel", None)
    if explicit is not None:
        return bool(explicit)
    if rec.source in HUMAN_GT_PV_SOURCES_V4:
        return False
    if rec.source.startswith(("syn_ctx", "syn_env", "crop_")):
        return False
    if rec.has_pv or any(b[0] in (0, 1) for b in rec.boxes):
        return False
    return True


def run_cached_teacher_autolabel(
    records: list[V2Record],
    model_path: Path,
    cache_dir: Path,
    imgsz: int = 960,
    conf: float = 0.35,
    device: str = "mps",
    batch_size: int = 8,
    predictor_fn: PredictorFn | None = None,
) -> dict[str, int]:
    """Auto-label records lacking PV labels using disk-cached teacher predictions."""
    stats: dict[str, int] = {
        "targeted_records": 0,
        "skipped_records": 0,
        "cache_hits": 0,
        "cache_misses": 0,
        "kept_person": 0,
        "kept_vehicle": 0,
        "dropped_nms": 0,
        "dropped_litter_overlap": 0,
        "dropped_invalid": 0,
    }
    teacher_name = Path(model_path).name
    resolved: list[tuple[V2Record, list[BBox5]]] = []
    misses: list[tuple[V2Record, str]] = []

    for rec in records:
        if not _should_autolabel_record(rec):
            stats["skipped_records"] += 1
            continue
        stats["targeted_records"] += 1
        img_path = Path(rec.image_path)
        image_md5 = _compute_md5(img_path) if img_path.is_file() else rec.sha256
        key = build_teacher_cache_key(image_md5, teacher_name, imgsz, conf)
        cached = load_teacher_cache(cache_dir, key)
        if cached is not None:
            stats["cache_hits"] += 1
            resolved.append((rec, cached))
        else:
            stats["cache_misses"] += 1
            misses.append((rec, key))

    if misses:
        fn = predictor_fn if predictor_fn is not None else _make_yolo_pv_predictor(Path(model_path))
        eff_batch = max(1, batch_size)
        for start in range(0, len(misses), eff_batch):
            chunk = misses[start : start + eff_batch]
            batch_paths = [Path(rec.image_path) for rec, _ in chunk]
            preds = fn(batch_paths, imgsz, conf, device)
            if len(preds) != len(chunk):
                raise RuntimeError(
                    f"Teacher predictor returned {len(preds)} results for {len(chunk)} images"
                )
            for (rec, key), raw_boxes in zip(chunk, preds):
                valid_pv, _ = _filter_valid_pv_boxes(raw_boxes)
                save_teacher_cache(cache_dir, key, valid_pv)
                resolved.append((rec, valid_pv))

    for rec, raw_pv in resolved:
        combined, rec_stats = _apply_nms_and_litter_filter(rec.boxes, raw_pv)
        rec.boxes = combined
        rec.has_litter = any(b[0] == 2 for b in combined)
        rec.has_pv = any(b[0] in (0, 1) for b in combined)
        for k, v in rec_stats.items():
            stats[k] += v

    return stats


def _parse_bdd100k_label(text: str) -> list[BBox5]:
    boxes: list[BBox5] = []
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        tokens = stripped.split()
        if len(tokens) != 5 or not (tokens[0].isascii() and tokens[0].isdigit()):
            continue
        try:
            raw_cls = int(tokens[0])
            cx, cy, w, h = float(tokens[1]), float(tokens[2]), float(tokens[3]), float(tokens[4])
        except ValueError:
            continue
        mapped = BDD100K_PV_MAP.get(raw_cls)
        if mapped is None or not _is_valid_box_coords(cx, cy, w, h):
            continue
        boxes.append((mapped, cx, cy, w, h))
    return boxes


def _evenly_spaced_indices(total: int, take: int) -> list[int]:
    if take >= total:
        return list(range(total))
    if take <= 0:
        return []
    if take == 1:
        return [total // 2]
    return [round(i * (total - 1) / (take - 1)) for i in range(take)]


def _round_robin_clip_sample(
    clip_lists: list[list[tuple[Path, Path]]],
    max_images: int,
) -> list[tuple[Path, Path]]:
    selected: list[tuple[Path, Path]] = []
    pos = [0] * len(clip_lists)
    while len(selected) < max_images:
        progressed = False
        for idx, frames in enumerate(clip_lists):
            if len(selected) >= max_images:
                break
            if pos[idx] < len(frames):
                selected.append(frames[pos[idx]])
                pos[idx] += 1
                progressed = True
        if not progressed:
            break
    return selected


def load_bdd100k_source(
    root: Path,
    max_images: int = 3500,
    seed: int = 42,
    max_per_clip: int = 6,
) -> list[V2Record]:
    """Load BDD100K train/val pairs with clip-level spacing and deterministic capping."""
    if max_images <= 0 or max_per_clip <= 0:
        return []

    base_root = root
    if (root / "extracted").is_dir() and not (root / "train").is_dir() and not (root / "val").is_dir():
        base_root = root / "extracted"
    if not base_root.is_dir():
        return []

    by_clip: dict[str, list[tuple[Path, Path]]] = defaultdict(list)
    for split_sub in ("train", "val"):
        img_dir = base_root / split_sub / "images"
        lbl_dir = base_root / split_sub / "labels"
        if not img_dir.is_dir() or not lbl_dir.is_dir():
            continue
        for img_path in sorted(img_dir.iterdir(), key=lambda p: p.name):
            if (
                not img_path.is_file()
                or img_path.name.startswith(".")
                or img_path.suffix.lower() not in ALLOWED_IMAGE_EXTS
            ):
                continue
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.is_file():
                continue
            clip_key = extract_bdd100k_clip_key(img_path.stem) or img_path.stem.lower()
            by_clip[clip_key].append((img_path, lbl_path))

    if not by_clip:
        return []

    rng = random.Random(seed)
    clip_keys = sorted(by_clip)
    rng.shuffle(clip_keys)

    per_clip_selected: list[list[tuple[Path, Path]]] = []
    for ck in clip_keys:
        frames = sorted(by_clip[ck], key=lambda pair: pair[0].name)
        indices = _evenly_spaced_indices(len(frames), max_per_clip)
        per_clip_selected.append([frames[i] for i in indices])

    chosen_pairs = _round_robin_clip_sample(per_clip_selected, max_images=max_images)

    records: list[V2Record] = []
    for idx, (img_path, lbl_path) in enumerate(chosen_pairs):
        try:
            lbl_text = lbl_path.read_text(encoding="utf-8", errors="replace")
            boxes = _parse_bdd100k_label(lbl_text)
            clip_key = extract_bdd100k_clip_key(img_path.stem) or img_path.stem.lower()
            rec = _build_record_from_image(
                img_path=img_path,
                source="bdd100k_hf",
                record_id=f"bdd100k_{idx:06d}",
                boxes=boxes,
                clip_key=clip_key,
            )
            rec.group_id = f"bdd100k_hf:{clip_key}"
            setattr(rec, "needs_autolabel", False)
            records.append(rec)
        except Exception:
            continue

    return records


def load_plitterstreet_capped(
    root: Path,
    max_images: int = 6000,
    seed: int = 42,
) -> list[V2Record]:
    """Load PLitterStreet via v2 loader and apply clip-balanced round-robin cap."""
    if max_images <= 0:
        return []

    raw_dir = root
    if (root / "extracted").is_dir() and not (root / "plitterstreet").is_dir():
        raw_dir = root.parent

    records, _ = _load_plitterstreet(raw_dir, cap=max(10_000_000, max_images), seed=seed)
    if len(records) <= max_images:
        return records

    clips: dict[str, list[V2Record]] = defaultdict(list)
    for rec in records:
        ck = rec.clip_key or extract_plitter_clip_key(rec.image_path) or rec.record_id
        clips[ck].append(rec)

    clip_keys = sorted(clips)
    rng = random.Random(seed)
    rng.shuffle(clip_keys)

    ordered_clips: list[list[V2Record]] = []
    for ck in clip_keys:
        frames = sorted(clips[ck], key=_plitter_frame_sort_key)
        ordered_clips.append(frames)

    selected: list[V2Record] = []
    pos = [0] * len(ordered_clips)
    while len(selected) < max_images:
        progressed = False
        for idx, frames in enumerate(ordered_clips):
            if len(selected) >= max_images:
                break
            if pos[idx] < len(frames):
                selected.append(frames[pos[idx]])
                pos[idx] += 1
                progressed = True
        if not progressed:
            break
    return selected


def load_plastopol_source(root: Path) -> list[V2Record]:
    """Load optional PlastOPol dataset (COCO JSON preferred, YOLO fallback; mapped to 2: litter)."""
    if not root.is_dir():
        logger.info("PlastOPol root not found (%s); returning 0 records.", root)
        return []

    # Prefer official merged COCO JSON (full_plastopol.json) if present
    coco_candidates = sorted(root.rglob("full_plastopol.json"), key=lambda p: str(p))
    if coco_candidates:
        coco_path = coco_candidates[0]
        img_root = root / "extracted" / "images"
        if not img_root.is_dir():
            img_root = root
        rel_map, name_map = _index_images_for_coco(img_root)
        boxes_by_name, c_stats = parse_coco_annotations(coco_path)
        records: list[V2Record] = []
        corrupt_skipped = 0
        unmatched = 0
        for idx, fname in enumerate(sorted(boxes_by_name)):
            boxes = boxes_by_name[fname]
            if not boxes:
                continue
            resolved = _resolve_coco_image_path(fname, rel_map, name_map)
            if resolved is None:
                unmatched += 1
                continue
            try:
                rec = _build_record_from_image(
                    img_path=resolved,
                    source="plastopol",
                    record_id=f"plastopol_{idx:06d}",
                    boxes=boxes,
                )
            except Exception:
                corrupt_skipped += 1
                continue
            records.append(rec)
        logger.info(
            "Loaded PlastOPol (COCO %s): %d records (unmatched=%d, corrupt=%d, invalid_boxes=%d).",
            coco_path.name,
            len(records),
            unmatched,
            corrupt_skipped,
            c_stats.get("invalid_boxes", 0),
        )
        return records

    has_split_dirs = any(
        (root / sub / "images").is_dir() for sub in ("train", "val", "valid", "test")
    )
    subdirs = ("train", "val", "valid", "test") if has_split_dirs else None
    records, stats = _load_yolo_source(
        source_root=root,
        source_name="plastopol",
        id_prefix="plastopol",
        skip_empty_labels=True,
        dedup_rf=True,
        cap=None,
        seed=42,
        subdirs=subdirs,
    )
    logger.info(
        "Loaded PlastOPol (YOLO): %d records (raw=%d, rf_dropped=%d).",
        len(records),
        stats.get("loaded_raw", 0),
        stats.get("rf_dups_dropped", 0),
    )
    return records


def select_hard_negatives(
    candidates: list[V2Record],
    fp_scores_by_id: dict[str, float],
    target_count: int,
    fp_low: float = 0.25,
    fp_high: float = 0.55,
) -> tuple[list[V2Record], dict[str, int]]:
    """Select hard negatives from zero-litter records while dropping contaminated >= fp_high."""
    stats: dict[str, int] = {
        "total_candidates": len(candidates),
        "skipped_has_litter": 0,
        "dropped_contaminated": 0,
        "hard_neg_pool": 0,
        "clean_neg_pool": 0,
        "selected_hard_neg": 0,
        "selected_clean_neg": 0,
        "selected_total": 0,
    }

    hard_pool: list[tuple[float, str, V2Record]] = []
    clean_pool: list[tuple[float, str, V2Record]] = []

    for rec in candidates:
        if rec.has_litter or any(b[0] == 2 for b in rec.boxes):
            stats["skipped_has_litter"] += 1
            continue
        score = fp_scores_by_id.get(rec.record_id)
        if score is not None and score >= fp_high:
            stats["dropped_contaminated"] += 1
            continue
        if score is not None and score >= fp_low:
            hard_pool.append((float(score), rec.record_id, rec))
        else:
            clean_score = float(score) if score is not None else -1.0
            clean_pool.append((clean_score, rec.record_id, rec))

    stats["hard_neg_pool"] = len(hard_pool)
    stats["clean_neg_pool"] = len(clean_pool)

    if target_count <= 0:
        return [], stats

    hard_pool.sort(key=lambda item: (-item[0], item[1]))
    clean_pool.sort(key=lambda item: (-item[0], item[1]))

    selected: list[V2Record] = []
    for _, _, rec in hard_pool[:target_count]:
        selected.append(rec)
    stats["selected_hard_neg"] = len(selected)

    remaining = target_count - len(selected)
    if remaining > 0:
        for _, _, rec in clean_pool[:remaining]:
            selected.append(rec)
        stats["selected_clean_neg"] = len(selected) - stats["selected_hard_neg"]

    stats["selected_total"] = len(selected)
    return selected, stats


def _pick_spread_anchors(
    small_litter: list[BBox5],
    img_w: int,
    img_h: int,
    max_crops: int,
    min_dist_px: float,
) -> list[BBox5]:
    ordered = sorted(small_litter, key=lambda b: (b[3] * b[4], b[1], b[2]))
    chosen: list[BBox5] = []
    for cand in ordered:
        if len(chosen) >= max_crops:
            break
        cx_px, cy_px = cand[1] * img_w, cand[2] * img_h
        if all(
            math.hypot(cx_px - a[1] * img_w, cy_px - a[2] * img_h) >= min_dist_px
            for a in chosen
        ):
            chosen.append(cand)
    return chosen


def generate_native_train_crops(
    train_records: list[V2Record],
    out_img_dir: Path,
    out_lbl_dir: Path,
    crop_size: int = 960,
    min_side: int = 1200,
    small_area_frac: float = 0.008,
    max_crops_per_img: int = 2,
    min_area_retention: float = 0.40,
    min_box_px: float = 4.0,
    seed: int = 42,
) -> tuple[list[V2Record], dict[str, int]]:
    """Generate native-resolution train-only crops around small litter boxes."""
    stats: dict[str, int] = {
        "eligible_images": 0,
        "skipped_low_res": 0,
        "skipped_source": 0,
        "skipped_no_small_litter": 0,
        "crops_generated": 0,
        "boxes_kept": 0,
        "boxes_dropped_retention": 0,
        "boxes_dropped_min_px": 0,
    }
    if max_crops_per_img <= 0 or crop_size <= 0:
        return [], stats

    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    crop_records: list[V2Record] = []
    used_stems: set[str] = {
        p.stem for p in out_img_dir.iterdir() if p.is_file()
    }
    jitter_max = max(0, int(crop_size * 0.08))

    for rec in train_records:
        if rec.source.startswith(("syn_ctx", "syn_env", "crop_")):
            stats["skipped_source"] += 1
            continue
        if rec.width > 0 and rec.height > 0 and min(rec.width, rec.height) < max(min_side, crop_size):
            stats["skipped_low_res"] += 1
            continue
        src_path = Path(rec.image_path)
        if not src_path.is_file():
            continue

        try:
            rgb = _load_transposed_rgb(src_path)
        except Exception:
            continue

        try:
            img_w, img_h = rgb.size
            if min(img_w, img_h) < max(min_side, crop_size):
                stats["skipped_low_res"] += 1
                continue

            img_area = float(img_w * img_h)
            small_litter = [
                b
                for b in rec.boxes
                if b[0] == 2 and (b[3] * img_w) * (b[4] * img_h) < small_area_frac * img_area
            ]
            if not small_litter:
                stats["skipped_no_small_litter"] += 1
                continue

            stats["eligible_images"] += 1
            anchors = _pick_spread_anchors(
                small_litter,
                img_w=img_w,
                img_h=img_h,
                max_crops=max_crops_per_img,
                min_dist_px=crop_size * 0.5,
            )

            parent_group = rec.group_id or rec.record_id
            for anchor_idx, anchor in enumerate(anchors):
                dx = rng.randint(-jitter_max, jitter_max) if jitter_max > 0 else 0
                dy = rng.randint(-jitter_max, jitter_max) if jitter_max > 0 else 0
                ax = anchor[1] * img_w
                ay = anchor[2] * img_h
                x1 = max(0, min(img_w - crop_size, int(round(ax - crop_size / 2.0 + dx))))
                y1 = max(0, min(img_h - crop_size, int(round(ay - crop_size / 2.0 + dy))))
                x2 = x1 + crop_size
                y2 = y1 + crop_size

                projected: list[BBox5] = []
                for cls_id, bx, by, bw, bh in rec.boxes:
                    ox1 = (bx - bw / 2.0) * img_w
                    oy1 = (by - bh / 2.0) * img_h
                    ox2 = (bx + bw / 2.0) * img_w
                    oy2 = (by + bh / 2.0) * img_h
                    orig_area = max(0.0, (ox2 - ox1) * (oy2 - oy1))
                    if orig_area <= 0.0:
                        continue

                    cx1 = max(float(x1), ox1)
                    cy1 = max(float(y1), oy1)
                    cx2 = min(float(x2), ox2)
                    cy2 = min(float(y2), oy2)
                    cw = cx2 - cx1
                    ch = cy2 - cy1
                    if cw <= 0.0 or ch <= 0.0:
                        continue

                    if (cw * ch) / orig_area < min_area_retention:
                        stats["boxes_dropped_retention"] += 1
                        continue
                    if min(cw, ch) < min_box_px:
                        stats["boxes_dropped_min_px"] += 1
                        continue

                    ncx = min(1.0, max(0.0, ((cx1 + cx2) / 2.0 - x1) / crop_size))
                    ncy = min(1.0, max(0.0, ((cy1 + cy2) / 2.0 - y1) / crop_size))
                    nw = min(1.0, max(1e-6, cw / crop_size))
                    nh = min(1.0, max(1e-6, ch / crop_size))
                    if _is_valid_box_coords(ncx, ncy, nw, nh):
                        projected.append((cls_id, ncx, ncy, nw, nh))

                if not any(b[0] == 2 for b in projected):
                    continue

                base_stem = f"crop_native_{_sanitize_stem(src_path.stem)}_{anchor_idx}"
                stem = base_stem
                suffix = 1
                while stem in used_stems:
                    stem = f"{base_stem}_{suffix}"
                    suffix += 1
                used_stems.add(stem)

                out_img = out_img_dir / f"{stem}.jpg"
                out_lbl = out_lbl_dir / f"{stem}.txt"
                crop_rgb = rgb.crop((x1, y1, x2, y2))
                try:
                    crop_rgb.save(out_img, format="JPEG", quality=95)
                    crop_dhash = compute_dhash(crop_rgb)
                finally:
                    crop_rgb.close()

                out_lbl.write_text(format_yolo_label(projected), encoding="utf-8")
                crop_sha = _compute_sha256(out_img)
                crop_rec = V2Record(
                    record_id=f"crop_{_sanitize_stem(rec.record_id)}_{anchor_idx}",
                    source="crop_native",
                    image_path=str(out_img),
                    sha256=crop_sha,
                    dhash=crop_dhash,
                    boxes=projected,
                    base_stem=canonical_base_stem(out_img.name),
                    clip_key=rec.clip_key,
                    width=crop_size,
                    height=crop_size,
                    group_id=parent_group,
                    has_litter=True,
                    has_pv=any(b[0] in (0, 1) for b in projected),
                )
                crop_records.append(crop_rec)
                stats["crops_generated"] += 1
                stats["boxes_kept"] += len(projected)
        finally:
            rgb.close()

    return crop_records, stats


def global_dedup_and_cluster_v4(
    records: list[V2Record],
    max_hamming: int = 5,
) -> tuple[list[V2Record], dict[str, int]]:
    """Priority-resolved SHA-256 + LSH cross-source dhash dedup + clip/group clustering."""
    prio_map = {src: idx for idx, src in enumerate(SOURCE_PRIORITY_V4)}
    unknown_prio = len(SOURCE_PRIORITY_V4)

    ordered = sorted(
        records,
        key=lambda rec: (prio_map.get(rec.source, unknown_prio), rec.source, rec.record_id),
    )

    seen_sha: set[str] = set()
    after_sha: list[V2Record] = []
    dropped_exact_sha256 = 0
    for rec in ordered:
        if rec.sha256 in seen_sha:
            dropped_exact_sha256 += 1
            continue
        seen_sha.add(rec.sha256)
        after_sha.append(rec)

    band_specs = _dhash_band_specs(max_hamming)
    m = len(after_sha)
    dropped = [False] * m
    dropped_cross_source_dhash = 0

    if band_specs and m > 1:
        buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
        for idx, rec in enumerate(after_sha):
            dh = rec.dhash
            for b_idx, (shift, mask) in enumerate(band_specs):
                buckets[(b_idx, (dh >> shift) & mask)].append(idx)

        for i in range(m):
            if dropped[i]:
                continue
            ri = after_sha[i]
            candidates: set[int] = set()
            for b_idx, (shift, mask) in enumerate(band_specs):
                for j in buckets[(b_idx, (ri.dhash >> shift) & mask)]:
                    if j > i and not dropped[j]:
                        candidates.add(j)

            for j in sorted(candidates):
                rj = after_sha[j]
                if rj.source == ri.source:
                    continue
                if hamming_distance(ri.dhash, rj.dhash) <= max_hamming:
                    dropped[j] = True
                    dropped_cross_source_dhash += 1

    surviving = [rec for idx, rec in enumerate(after_sha) if not dropped[idx]]

    k = len(surviving)
    parent = list(range(k))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            if ri < rj:
                parent[rj] = ri
            else:
                parent[ri] = rj

    if band_specs and k > 1:
        surv_buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
        for idx, rec in enumerate(surviving):
            dh = rec.dhash
            for b_idx, (shift, mask) in enumerate(band_specs):
                surv_buckets[(b_idx, (dh >> shift) & mask)].append(idx)

        for i in range(k):
            ri = surviving[i]
            cand_indices: set[int] = set()
            for b_idx, (shift, mask) in enumerate(band_specs):
                for j in surv_buckets[(b_idx, (ri.dhash >> shift) & mask)]:
                    if j > i and surviving[j].source == ri.source:
                        cand_indices.add(j)
            for j in cand_indices:
                if hamming_distance(ri.dhash, surviving[j].dhash) <= max_hamming:
                    union(i, j)

    stem_groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    clip_groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    for idx, rec in enumerate(surviving):
        if rec.base_stem:
            stem_groups[(rec.source, rec.base_stem)].append(idx)
        if rec.clip_key:
            clip_groups[(rec.source, rec.clip_key)].append(idx)

    for indices in stem_groups.values():
        if len(indices) > 1:
            head = indices[0]
            for idx in indices[1:]:
                union(head, idx)

    for indices in clip_groups.values():
        if len(indices) > 1:
            head = indices[0]
            for idx in indices[1:]:
                union(head, idx)

    components: dict[int, list[V2Record]] = defaultdict(list)
    for idx, rec in enumerate(surviving):
        components[find(idx)].append(rec)

    near_dup_groups_merged = 0
    for comp_recs in components.values():
        if len(comp_recs) > 1:
            near_dup_groups_merged += 1
        src = comp_recs[0].source
        min_id = min(r.record_id for r in comp_recs)
        gid = f"{src}_g{min_id}"
        for rec in comp_recs:
            rec.group_id = gid

    stats = {
        "dropped_exact_sha256": dropped_exact_sha256,
        "dropped_cross_source_dhash": dropped_cross_source_dhash,
        "near_dup_groups_merged": near_dup_groups_merged,
        "total_groups": len(components),
    }
    return surviving, stats


def verify_no_leakage_v4(splits: dict[str, list[V2Record]]) -> None:
    """Verify v2 leakage invariants plus BDD100K clip isolation and val/test crop/synthetic purity."""
    verify_no_leakage_v2(splits)

    clip_to_split: dict[tuple[str, str], str] = {}
    val_test_crop_count = 0
    val_test_synthetic_count = 0

    for split_name, recs in splits.items():
        for rec in recs:
            if rec.clip_key:
                ck_key = (rec.source, rec.clip_key)
                prev_split = clip_to_split.get(ck_key)
                if prev_split is not None and prev_split != split_name:
                    raise AssertionError(
                        f"Clip leakage detected for {ck_key}: in {prev_split} and {split_name}"
                    )
                clip_to_split[ck_key] = split_name

            if split_name in ("val", "test"):
                stem = Path(rec.image_path).stem
                if rec.source.startswith("crop_") or stem.startswith("crop_native_"):
                    val_test_crop_count += 1
                if rec.source.startswith(("syn_ctx", "syn_env")) or stem.startswith(
                    ("syn_ctx_", "syn_env_")
                ):
                    val_test_synthetic_count += 1

    if val_test_crop_count != 0:
        raise AssertionError(
            f"Crop leakage detected in val/test: val_test_crop_count={val_test_crop_count}"
        )
    if val_test_synthetic_count != 0:
        raise AssertionError(
            f"Synthetic leakage detected in val/test: val_test_synthetic_count={val_test_synthetic_count}"
        )


def _scan_exported_split_stats_v4(
    out_dir: Path,
) -> tuple[
    dict[str, int],
    dict[str, dict[str, int]],
    dict[str, dict[str, int]],
    dict[str, int],
    dict[str, dict[str, int]],
    list[BBox5],
    int,
    int,
]:
    split_image_counts: dict[str, int] = {}
    split_class_box_counts: dict[str, dict[str, int]] = {}
    split_image_with_class_counts: dict[str, dict[str, int]] = {}
    split_empty_bg_counts: dict[str, int] = {}
    split_litter_size_buckets: dict[str, dict[str, int]] = {}
    total_litter_boxes: list[BBox5] = []
    val_test_synthetic_count = 0
    val_test_crop_count = 0

    for split_name in ("train", "val", "test"):
        img_dir = out_dir / "images" / split_name
        lbl_dir = out_dir / "labels" / split_name
        img_files = sorted(
            p
            for p in img_dir.iterdir()
            if p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTS
        )
        split_image_counts[split_name] = len(img_files)
        box_counts = {name: 0 for name in CLASS_NAMES.values()}
        img_class_counts = {name: 0 for name in CLASS_NAMES.values()}
        empty_bg = 0
        split_boxes: list[BBox5] = []

        for img_p in img_files:
            if split_name in ("val", "test"):
                if img_p.stem.startswith(("syn_ctx_", "syn_env_")):
                    val_test_synthetic_count += 1
                if img_p.stem.startswith("crop_native_"):
                    val_test_crop_count += 1
            lbl_p = lbl_dir / f"{img_p.stem}.txt"
            boxes: list[BBox5] = []
            if lbl_p.is_file():
                for line in lbl_p.read_text(encoding="utf-8").splitlines():
                    parts = line.strip().split()
                    if len(parts) != 5:
                        continue
                    cls_id = int(parts[0])
                    boxes.append(
                        (
                            cls_id,
                            float(parts[1]),
                            float(parts[2]),
                            float(parts[3]),
                            float(parts[4]),
                        )
                    )
            if not boxes:
                empty_bg += 1
            seen_classes: set[int] = set()
            for box in boxes:
                cls_id = box[0]
                box_counts[CLASS_NAMES[cls_id]] += 1
                seen_classes.add(cls_id)
                if cls_id == 2:
                    split_boxes.append(box)
                    total_litter_boxes.append(box)
            for cls_id in seen_classes:
                img_class_counts[CLASS_NAMES[cls_id]] += 1

        split_class_box_counts[split_name] = box_counts
        split_image_with_class_counts[split_name] = img_class_counts
        split_empty_bg_counts[split_name] = empty_bg
        split_litter_size_buckets[split_name] = _compute_litter_size_buckets(split_boxes)

    if val_test_crop_count != 0:
        raise AssertionError(f"Exported crop leakage in val/test: {val_test_crop_count}")
    if val_test_synthetic_count != 0:
        raise AssertionError(
            f"Exported synthetic leakage in val/test: {val_test_synthetic_count}"
        )

    return (
        split_image_counts,
        split_class_box_counts,
        split_image_with_class_counts,
        split_empty_bg_counts,
        split_litter_size_buckets,
        total_litter_boxes,
        val_test_crop_count,
        val_test_synthetic_count,
    )


def _format_markdown_report(manifest: dict[str, object]) -> str:
    split_counts = manifest["split_image_counts"]
    class_boxes = manifest["split_class_box_counts"]
    lines = [
        "# Dataset v4 Build Report",
        "",
        f"- **Seed**: `{manifest['seed']}`",
        f"- **Teacher**: `{manifest['teacher_model']}` (`imgsz={manifest['teacher_imgsz']}`, `conf={manifest['teacher_conf']}`)",
        f"- **Leakage Check**: `{manifest['leakage_check']}`",
        f"- **Group Count**: `{manifest['group_count']}`",
        f"- **val/test Crop Count**: `{manifest['val_test_crop_count']}`",
        f"- **val/test Synthetic Count**: `{manifest['val_test_synthetic_count']}`",
        "",
        "## Split Summary",
        "",
        "| Split | Images | Person Boxes | Vehicle Boxes | Litter Boxes | Empty BG |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    empty_bg = manifest["split_empty_bg_counts"]
    for split_name in ("train", "val", "test"):
        cb = class_boxes[split_name]
        lines.append(
            f"| `{split_name}` | {split_counts[split_name]} | "
            f"{cb['person']} | {cb['vehicle']} | {cb['litter']} | {empty_bg[split_name]} |"
        )
    lines.append("")
    lines.append("## Real Source Counts")
    lines.append("")
    lines.append("| Source | Count |")
    lines.append("|---|---:|")
    for src, cnt in manifest["sources_final_real_counts"].items():
        lines.append(f"| `{src}` | {cnt} |")
    lines.append("")
    return "\n".join(lines)


def _mine_negative_fp_scores(
    records: list[V2Record],
    mine_model_path: Path,
    device: str,
    batch_size: int = 8,
    imgsz: int = 640,
    conf: float = 0.20,
) -> dict[str, float]:
    """Score zero-litter candidates with a mining checkpoint for max litter (class 2) conf."""
    from ultralytics import YOLO

    zero_litter = [
        r for r in records if not r.has_litter and all(b[0] != 2 for b in r.boxes)
    ]
    if not zero_litter:
        return {}

    model = YOLO(str(mine_model_path))
    scores: dict[str, float] = {}
    eff_batch = max(1, batch_size)
    for start in range(0, len(zero_litter), eff_batch):
        chunk = zero_litter[start : start + eff_batch]
        imgs: list[Image.Image] = []
        try:
            for rec in chunk:
                imgs.append(_load_transposed_rgb(Path(rec.image_path)))
            results = model.predict(
                imgs,
                conf=conf,
                imgsz=imgsz,
                verbose=False,
                device=device,
            )
        finally:
            for im in imgs:
                im.close()

        for rec, res in zip(chunk, results):
            dets = _extract_coco_detections(res)
            litter_confs = [s for c, _, _, _, _, s in dets if c == 2]
            if litter_confs:
                scores[rec.record_id] = max(litter_confs)
    return scores


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build leakage-free Dataset v4 for litter-edge-ml."
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=Path("/Volumes/T7/hobbies/litter-edge-ml/data/raw_datasets"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/Volumes/T7/hobbies/litter-edge-ml/data/datasets/v4"),
    )
    parser.add_argument(
        "--yaml-out",
        type=Path,
        default=Path("/Volumes/T7/hobbies/litter-edge-ml/configs/dataset_v4.yaml"),
    )
    parser.add_argument(
        "--report-out",
        type=Path,
        default=Path("/Volumes/T7/hobbies/litter-edge-ml/docs/dataset_v4_report.md"),
    )
    parser.add_argument(
        "--teacher-model",
        type=Path,
        default=Path(DEFAULT_TEACHER_MODEL),
    )
    parser.add_argument(
        "--teacher-cache-dir",
        type=Path,
        default=Path(DEFAULT_TEACHER_CACHE_DIR),
    )
    parser.add_argument("--teacher-imgsz", type=int, default=960)
    parser.add_argument("--teacher-conf", type=float, default=0.35)
    parser.add_argument("--bdd100k-max", type=int, default=3500)
    parser.add_argument("--bdd100k-per-clip", type=int, default=6)
    parser.add_argument("--plitter-max", type=int, default=6000)
    parser.add_argument("--visdrone-max", type=int, default=1200)
    parser.add_argument("--exdark-max", type=int, default=1000)
    parser.add_argument("--coco-max", type=int, default=1000)
    parser.add_argument("--uci-max", type=int, default=950)
    parser.add_argument("--cap-waste-yolo", type=int, default=1500)
    parser.add_argument("--cap-garbage6", type=int, default=1000)
    parser.add_argument("--cap-garbage7", type=int, default=1000)
    parser.add_argument("--syn-ctx-count", type=int, default=2500)
    parser.add_argument("--syn-env-count", type=int, default=800)
    parser.add_argument("--crop-size", type=int, default=960)
    parser.add_argument("--max-crops-per-img", type=int, default=2)
    parser.add_argument("--max-side", type=int, default=1280)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--mine-model", type=Path, default=None)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-teacher", action="store_true")
    parser.add_argument("--skip-synthetic", action="store_true")
    parser.add_argument("--skip-crops", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args(argv)
    raw_root = args.raw_root.resolve()
    out_dir = args.output_dir.resolve()
    yaml_out = args.yaml_out.resolve()
    report_out = args.report_out.resolve()

    if args.dry_run:
        plan = {
            "dry_run": True,
            "raw_root": str(raw_root),
            "raw_root_exists": raw_root.is_dir(),
            "output_dir": str(out_dir),
            "yaml_out": str(yaml_out),
            "report_out": str(report_out),
            "teacher_model": str(args.teacher_model),
            "teacher_cache_dir": str(args.teacher_cache_dir),
            "teacher_imgsz": args.teacher_imgsz,
            "teacher_conf": args.teacher_conf,
            "skip_teacher": args.skip_teacher,
            "bdd100k_exists": (raw_root / "bdd100k_hf").is_dir(),
            "plitter_max": args.plitter_max,
            "bdd100k_max": args.bdd100k_max,
            "bdd100k_per_clip": args.bdd100k_per_clip,
            "visdrone_max": args.visdrone_max,
            "exdark_max": args.exdark_max,
            "coco_max": args.coco_max,
            "uci_max": args.uci_max,
            "syn_ctx_count": args.syn_ctx_count,
            "syn_env_count": args.syn_env_count,
            "crop_size": args.crop_size,
            "max_crops_per_img": args.max_crops_per_img,
            "mine_model": str(args.mine_model) if args.mine_model else None,
            "device": args.device,
            "seed": args.seed,
        }
        print(json.dumps(plan, indent=2))
        return

    source_load_stats: dict[str, dict[str, int]] = {}
    all_candidates: list[V2Record] = []

    # 1. Real litter sources
    uav_recs, uav_stats, uav_coco_jsons = _load_uavvaste_hf(raw_root)
    source_load_stats["uavvaste_hf"] = uav_stats
    all_candidates.extend(uav_recs)

    pl_recs = load_plitterstreet_capped(
        raw_root, max_images=args.plitter_max, seed=args.seed
    )
    source_load_stats["plitterstreet"] = {"after_cap": len(pl_recs)}
    all_candidates.extend(pl_recs)

    plastopol_recs = load_plastopol_source(raw_root / "plastopol")
    source_load_stats["plastopol"] = {"loaded_raw": len(plastopol_recs)}
    all_candidates.extend(plastopol_recs)

    taco_recs, taco_stats = _load_coco_or_yolo_source(
        raw_root / "taco_kaggle", "taco_kaggle", "taco"
    )
    source_load_stats["taco_kaggle"] = taco_stats
    all_candidates.extend(taco_recs)

    dt_recs, dt_stats = _load_yolo_source(
        raw_root / "Domestic Trash.v1i.yolo26",
        "domestic_trash",
        "dt",
        skip_empty_labels=False,
        dedup_rf=False,
        cap=None,
        seed=args.seed,
    )
    source_load_stats["domestic_trash"] = dt_stats
    all_candidates.extend(dt_recs)

    wy_recs, wy_stats = _load_yolo_source(
        raw_root / "waste_detection_yolo",
        "waste_detection_yolo",
        "wy",
        skip_empty_labels=True,
        dedup_rf=True,
        cap=args.cap_waste_yolo,
        seed=args.seed,
    )
    source_load_stats["waste_detection_yolo"] = wy_stats
    all_candidates.extend(wy_recs)

    g7_recs, g7_stats = _load_yolo_source(
        raw_root / "garbage_dataset_plusyaml" / "Garbage_dataset_PlusYaml",
        "garbage_dataset_plusyaml",
        "g7",
        skip_empty_labels=True,
        dedup_rf=True,
        cap=args.cap_garbage7,
        seed=args.seed,
    )
    source_load_stats["garbage_dataset_plusyaml"] = g7_stats
    all_candidates.extend(g7_recs)

    g6_recs, g6_stats = _load_yolo_source(
        raw_root / "garbage_detection_6cls" / "GARBAGE CLASSIFICATION",
        "garbage_detection_6cls",
        "g6",
        skip_empty_labels=True,
        dedup_rf=True,
        cap=args.cap_garbage6,
        seed=args.seed,
    )
    source_load_stats["garbage_detection_6cls"] = g6_stats
    all_candidates.extend(g6_recs)

    # 2. Human-GT street / weather / PV sources
    bdd_root = raw_root / "bdd100k_hf" / "extracted"
    if not bdd_root.is_dir():
        bdd_root = raw_root / "bdd100k_hf"
    bdd_recs = load_bdd100k_source(
        bdd_root,
        max_images=args.bdd100k_max,
        seed=args.seed,
        max_per_clip=args.bdd100k_per_clip,
    )
    source_load_stats["bdd100k_hf"] = {"after_cap": len(bdd_recs)}
    all_candidates.extend(bdd_recs)

    vd_recs, vd_stats = _load_visdrone_det(
        raw_root, cap=args.visdrone_max, seed=args.seed
    )
    source_load_stats["visdrone_det"] = vd_stats
    all_candidates.extend(vd_recs)

    ex_recs, ex_stats = _load_exdark_hf(
        raw_root, cap=args.exdark_max, seed=args.seed
    )
    source_load_stats["exdark_hf"] = ex_stats
    all_candidates.extend(ex_recs)

    coco_recs, coco_stats = _load_coco_val2017(
        raw_root, cap=args.coco_max, seed=args.seed
    )
    source_load_stats["coco_val2017"] = coco_stats
    all_candidates.extend(coco_recs)

    # 3. UCI no-garbage: cached teacher auto-label + optional hard-negative mining
    uci_recs, uci_stats = _load_uci_no_garbage(raw_root)
    if args.skip_teacher:
        uci_autolabel_stats: dict[str, int] = {"skipped": 1}
        pv_candidates: list[V2Record] = []
        bg_candidates = list(uci_recs)
    else:
        uci_autolabel_stats = run_cached_teacher_autolabel(
            uci_recs,
            model_path=args.teacher_model,
            cache_dir=args.teacher_cache_dir,
            imgsz=args.teacher_imgsz,
            conf=args.teacher_conf,
            device=args.device,
            batch_size=args.batch_size,
        )
        pv_candidates = [r for r in uci_recs if len(r.boxes) > 0]
        bg_candidates = [r for r in uci_recs if len(r.boxes) == 0]

    for r in uci_recs:
        setattr(r, "needs_autolabel", False)

    rng = random.Random(args.seed)
    pv_cap = int(args.uci_max * 0.75)
    bg_cap = max(0, args.uci_max - pv_cap)
    sampled_pv = _balanced_sample_uci_pv(pv_candidates, pv_cap, rng)

    hard_neg_stats: dict[str, int] = {"mining_skipped": 1}
    if args.mine_model is not None and bg_candidates:
        fp_scores = _mine_negative_fp_scores(
            bg_candidates,
            mine_model_path=args.mine_model,
            device=args.device,
            batch_size=args.batch_size,
        )
        sampled_bg, hard_neg_stats = select_hard_negatives(
            bg_candidates, fp_scores_by_id=fp_scores, target_count=bg_cap
        )
    else:
        bg_pool = sorted(bg_candidates, key=lambda r: r.record_id)
        rng.shuffle(bg_pool)
        sampled_bg = bg_pool[:bg_cap]

    uci_stats["sampled_pv"] = len(sampled_pv)
    uci_stats["sampled_bg"] = len(sampled_bg)
    source_load_stats["uci_no_garbage"] = uci_stats
    all_candidates.extend(sampled_pv)
    all_candidates.extend(sampled_bg)

    # 4. Global dedup & cluster across all real records
    surviving_records, dedup_stats = global_dedup_and_cluster_v4(
        all_candidates, max_hamming=5
    )

    # 5. Cached teacher auto-label ONLY on records lacking PV (never HUMAN_GT_PV_SOURCES_V4)
    if args.skip_teacher:
        litter_autolabel_stats: dict[str, int] = {"skipped": 1}
    else:
        litter_autolabel_stats = run_cached_teacher_autolabel(
            surviving_records,
            model_path=args.teacher_model,
            cache_dir=args.teacher_cache_dir,
            imgsz=args.teacher_imgsz,
            conf=args.teacher_conf,
            device=args.device,
            batch_size=args.batch_size,
        )

    # 6. Leakage-free 80/10/10 split + verification
    splits = stratified_group_split_v2(
        surviving_records, ratios=(0.8, 0.1, 0.1), seed=args.seed
    )
    verify_no_leakage_v4(splits)

    # 7. Export all real train/val/test images & labels
    _export_splits_v2(splits, out_dir, max_side=args.max_side)

    # 8. Native-resolution train-only crops
    if args.skip_crops:
        crop_stats: dict[str, int] = {"skipped": 1, "crops_generated": 0}
        crop_records: list[V2Record] = []
    else:
        crop_records, crop_stats = generate_native_train_crops(
            splits["train"],
            out_img_dir=out_dir / "images" / "train",
            out_lbl_dir=out_dir / "labels" / "train",
            crop_size=args.crop_size,
            max_crops_per_img=args.max_crops_per_img,
            seed=args.seed,
        )

    # 9. Synthetic generation strictly into train/
    if args.skip_synthetic:
        synthetic_stats: dict[str, object] = {
            "skipped": True,
            "cutouts_extracted": 0,
            "contextual_generated": 0,
            "env_aug_generated": 0,
        }
    else:
        cutouts = _extract_train_cutouts(raw_root, splits["train"], uav_coco_jsons)
        syn_stats = generate_synthetic_train_split(
            train_img_dir=out_dir / "images" / "train",
            train_lbl_dir=out_dir / "labels" / "train",
            cutouts=cutouts,
            pv_bg_sources={
                "bdd100k_hf",
                "visdrone_det",
                "exdark_hf",
                "coco_val2017",
                "uci_no_garbage",
            },
            real_litter_sources={
                "taco_kaggle",
                "uavvaste_hf",
                "plitterstreet",
                "plastopol",
                "domestic_trash",
                "waste_detection_yolo",
            },
            num_contextual=args.syn_ctx_count,
            num_env_aug=args.syn_env_count,
            seed=args.seed,
        )
        synthetic_stats = {
            "skipped": False,
            "cutouts_extracted": len(cutouts),
            **syn_stats,
        }

    # Final leakage audit including train crops
    verify_no_leakage_v4(
        {
            "train": splits["train"] + crop_records,
            "val": splits["val"],
            "test": splits["test"],
        }
    )

    real_source_counts: dict[str, int] = defaultdict(int)
    real_split_image_counts: dict[str, int] = {}
    all_groups: set[str] = set()
    for split_name in ("train", "val", "test"):
        recs = splits[split_name]
        real_split_image_counts[split_name] = len(recs)
        for rec in recs:
            all_groups.add(rec.group_id)
            real_source_counts[rec.source] += 1

    (
        split_image_counts,
        split_class_box_counts,
        split_image_with_class_counts,
        split_empty_bg_counts,
        split_litter_size_buckets,
        total_litter_boxes,
        val_test_crop_count,
        val_test_synthetic_count,
    ) = _scan_exported_split_stats_v4(out_dir)

    manifest: dict[str, object] = {
        "seed": args.seed,
        "teacher_model": str(args.teacher_model),
        "teacher_cache_dir": str(args.teacher_cache_dir),
        "teacher_imgsz": args.teacher_imgsz,
        "teacher_conf": args.teacher_conf,
        "max_side": args.max_side,
        "sources_final_real_counts": dict(sorted(real_source_counts.items())),
        "real_split_image_counts": real_split_image_counts,
        "source_load_stats": source_load_stats,
        "dedup_stats": dedup_stats,
        "autolabel_stats": {
            "litter_sources": litter_autolabel_stats,
            "uci_no_garbage": uci_autolabel_stats,
        },
        "hard_negative_stats": hard_neg_stats,
        "native_crop_stats": crop_stats,
        "synthetic_stats": synthetic_stats,
        "val_test_crop_count": val_test_crop_count,
        "val_test_synthetic_count": val_test_synthetic_count,
        "split_image_counts": split_image_counts,
        "split_class_box_counts": split_class_box_counts,
        "split_image_with_class_counts": split_image_with_class_counts,
        "split_empty_bg_counts": split_empty_bg_counts,
        "litter_size_buckets_640px": {
            "total": _compute_litter_size_buckets(total_litter_boxes),
            "by_split": split_litter_size_buckets,
        },
        "group_count": len(all_groups),
        "leakage_check": "PASSED",
    }

    (out_dir / "manifest_v4.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    _write_dataset_yaml(yaml_out, out_dir)
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(_format_markdown_report(manifest), encoding="utf-8")

    print(
        f"Dataset v4 built at {out_dir}: "
        f"train={split_image_counts['train']} "
        f"(real={real_split_image_counts['train']}), "
        f"val={split_image_counts['val']}, "
        f"test={split_image_counts['test']}, "
        f"groups={len(all_groups)}"
    )


if __name__ == "__main__":  # pragma: no cover
    main()
