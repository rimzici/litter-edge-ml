"""Build Dataset v3: multi-source litter + human-GT person/vehicle (VisDrone,
ExDark, COCO val2017) + clean UCI negatives + train-only synthetic contextual
paste & environmental augmentations, with LSH global dhash dedup/clustering and
leakage-free stratified group splitting.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import statistics
import sys
from typing import Iterable

from PIL import Image, ImageStat

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_dataset_v1 import (  # noqa: E402
    BBox5,
    CLASS_NAMES,
    _balanced_sample_uci_pv,
    _is_valid_box_coords,
    _load_transposed_rgb,
    _sanitize_stem,
    _write_dataset_yaml,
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
    _resolve_coco_image_path,
    _run_batch_autolabel_v2,
    parse_coco_annotations,
    stratified_group_split_v2,
    verify_no_leakage_v2,
)
from scripts.generate_synthetic_litter import (  # noqa: E402
    Cutout,
    extract_coco_polygon_cutouts,
    generate_synthetic_train_split,
)

SOURCE_PRIORITY_V3: list[str] = [
    "uavvaste_hf",
    "plitterstreet",
    "taco_kaggle",
    "domestic_trash",
    "waste_detection_yolo",
    "garbage_dataset_plusyaml",
    "garbage_detection_6cls",
    "visdrone_det",
    "exdark_hf",
    "coco_val2017",
    "uci_no_garbage",
]

COCO_EXCLUDED_LITTER_ADJACENT_IDS: set[int] = {
    27,
    31,
    33,
    44,
    46,
    47,
    48,
    49,
    50,
    51,
    52,
    53,
    54,
    55,
    56,
    57,
    58,
    59,
    60,
    61,
}

COCO_PV_MAP: dict[int, int] = {
    1: 0,
    2: 1,
    3: 1,
    4: 1,
    6: 1,
    8: 1,
}

VISDRONE_PV_MAP: dict[int, int] = {
    1: 0,
    2: 0,
    3: 1,
    4: 1,
    5: 1,
    6: 1,
    7: 1,
    8: 1,
    9: 1,
    10: 1,
}

EXDARK_PV_MAP: dict[str, int] = {
    "people": 0,
    "person": 0,
    "bicycle": 1,
    "car": 1,
    "motorbike": 1,
    "motorcycle": 1,
    "bus": 1,
}

EXDARK_EXCLUDED_CLASSES: set[str] = {"bottle", "cup"}
HUMAN_GT_PV_SOURCES: set[str] = {"visdrone_det", "exdark_hf", "coco_val2017"}

_SPLIT_MARKERS: tuple[str, ...] = ("train", "val", "valid", "test")


def _clamp_xywh_to_yolo(
    x: float,
    y: float,
    w: float,
    h: float,
    img_w: float,
    img_h: float,
    cls_id: int,
) -> BBox5 | None:
    """Clamp pixel [x, y, w, h] box to [0, img_w] x [0, img_h] and convert to YOLO."""
    if img_w <= 0.0 or img_h <= 0.0 or w <= 0.0 or h <= 0.0:
        return None
    x1 = max(0.0, min(img_w, x))
    y1 = max(0.0, min(img_h, y))
    x2 = max(0.0, min(img_w, x + w))
    y2 = max(0.0, min(img_h, y + h))
    if x2 <= x1 or y2 <= y1:
        return None
    nw = (x2 - x1) / img_w
    nh = (y2 - y1) / img_h
    ncx = (x1 + x2) / (2.0 * img_w)
    ncy = (y1 + y2) / (2.0 * img_h)
    if not _is_valid_box_coords(ncx, ncy, nw, nh):
        return None
    return (cls_id, ncx, ncy, nw, nh)


def parse_visdrone_label(
    text: str,
    img_w: int,
    img_h: int,
) -> tuple[list[BBox5], int]:
    """Parse VisDrone-DET annotation text into normalized person/vehicle BBox5 tuples."""
    boxes: list[BBox5] = []
    skipped_count = 0
    dims_ok = (
        isinstance(img_w, int)
        and isinstance(img_h, int)
        and not isinstance(img_w, bool)
        and not isinstance(img_h, bool)
        and img_w > 0
        and img_h > 0
    )

    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        if not dims_ok:
            skipped_count += 1
            continue

        parts = [p.strip() for p in stripped.split(",")]
        if len(parts) != 8:
            skipped_count += 1
            continue

        try:
            bl = float(parts[0])
            bt = float(parts[1])
            bw = float(parts[2])
            bh = float(parts[3])
            score = float(parts[4])
            cat_tok = parts[5]
            if not (cat_tok.lstrip("-").isdigit()):
                skipped_count += 1
                continue
            obj_cat = int(cat_tok)
        except ValueError:
            skipped_count += 1
            continue

        if not all(math.isfinite(v) for v in (bl, bt, bw, bh, score)):
            skipped_count += 1
            continue
        if score <= 0.0 or obj_cat not in VISDRONE_PV_MAP or bw <= 0.0 or bh <= 0.0:
            skipped_count += 1
            continue

        box = _clamp_xywh_to_yolo(
            bl,
            bt,
            bw,
            bh,
            float(img_w),
            float(img_h),
            VISDRONE_PV_MAP[obj_cat],
        )
        if box is None:
            skipped_count += 1
            continue
        boxes.append(box)

    return boxes, skipped_count


def parse_exdark_label(
    text: str,
    img_w: int,
    img_h: int,
) -> tuple[list[BBox5], bool, int]:
    """Parse ExDark bbGt v3 annotation text; signal full-image exclusion on bottle/cup."""
    non_comment_lines: list[list[str]] = []
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("%"):
            continue
        tokens = stripped.split()
        if tokens and tokens[0].lower() in EXDARK_EXCLUDED_CLASSES:
            return [], True, 0
        non_comment_lines.append(tokens)

    boxes: list[BBox5] = []
    skipped_count = 0
    dims_ok = (
        isinstance(img_w, int)
        and isinstance(img_h, int)
        and not isinstance(img_w, bool)
        and not isinstance(img_h, bool)
        and img_w > 0
        and img_h > 0
    )

    for tokens in non_comment_lines:
        if not dims_ok or len(tokens) < 5:
            skipped_count += 1
            continue

        cls_name = tokens[0].lower()
        unified_cls = EXDARK_PV_MAP.get(cls_name)
        if unified_cls is None:
            skipped_count += 1
            continue

        try:
            left = float(tokens[1])
            top = float(tokens[2])
            bw = float(tokens[3])
            bh = float(tokens[4])
        except ValueError:
            skipped_count += 1
            continue

        if not all(math.isfinite(v) for v in (left, top, bw, bh)) or bw <= 0.0 or bh <= 0.0:
            skipped_count += 1
            continue

        box = _clamp_xywh_to_yolo(
            left,
            top,
            bw,
            bh,
            float(img_w),
            float(img_h),
            unified_cls,
        )
        if box is None:
            skipped_count += 1
            continue
        boxes.append(box)

    return boxes, False, skipped_count


def parse_coco_pv_filtered(
    coco_json_path: Path,
) -> tuple[dict[str, list[BBox5]], dict[str, int]]:
    """Parse COCO JSON keeping only person/vehicle images free of litter-adjacent items."""
    data = json.loads(coco_json_path.read_text(encoding="utf-8"))
    images_list = data.get("images", [])
    annotations_list = data.get("annotations", [])

    img_by_id: dict[int, dict] = {}
    for img in images_list:
        if isinstance(img, dict) and "id" in img and "file_name" in img:
            img_by_id[int(img["id"])] = img

    # Pass 1: identify all images containing any litter-adjacent category
    excluded_img_ids: set[int] = set()
    for ann in annotations_list:
        if not isinstance(ann, dict):
            continue
        img_id = ann.get("image_id")
        cat_id = ann.get("category_id")
        if img_id is None or cat_id is None:
            continue
        try:
            if int(cat_id) in COCO_EXCLUDED_LITTER_ADJACENT_IDS:
                excluded_img_ids.add(int(img_id))
        except (TypeError, ValueError):
            continue

    stats: dict[str, int] = {
        "images_total": len(img_by_id),
        "images_excluded_litter_adjacent": len(excluded_img_ids & set(img_by_id)),
        "images_kept": 0,
        "images_dropped_no_pv": 0,
        "kept_boxes": 0,
        "kept_person_boxes": 0,
        "kept_vehicle_boxes": 0,
        "ignored_other_boxes": 0,
        "invalid_boxes": 0,
    }

    # Pass 2: collect COCO_PV_MAP boxes for clean images
    boxes_by_img_id: dict[int, list[BBox5]] = defaultdict(list)
    for ann in annotations_list:
        if not isinstance(ann, dict):
            continue
        raw_img_id = ann.get("image_id")
        raw_cat_id = ann.get("category_id")
        if raw_img_id is None or raw_cat_id is None:
            stats["invalid_boxes"] += 1
            continue
        try:
            img_id = int(raw_img_id)
            cat_id = int(raw_cat_id)
        except (TypeError, ValueError):
            stats["invalid_boxes"] += 1
            continue

        if img_id in excluded_img_ids:
            continue
        if img_id not in img_by_id:
            stats["invalid_boxes"] += 1
            continue

        unified_cls = COCO_PV_MAP.get(cat_id)
        if unified_cls is None:
            stats["ignored_other_boxes"] += 1
            continue

        img_info = img_by_id[img_id]
        try:
            img_w = float(img_info.get("width"))
            img_h = float(img_info.get("height"))
        except (TypeError, ValueError):
            stats["invalid_boxes"] += 1
            continue
        if not (math.isfinite(img_w) and math.isfinite(img_h) and img_w > 0.0 and img_h > 0.0):
            stats["invalid_boxes"] += 1
            continue

        bbox = ann.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            stats["invalid_boxes"] += 1
            continue
        try:
            bx, by, bw, bh = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
        except (TypeError, ValueError):
            stats["invalid_boxes"] += 1
            continue

        if not all(math.isfinite(v) for v in (bx, by, bw, bh)) or bw <= 0.0 or bh <= 0.0:
            stats["invalid_boxes"] += 1
            continue

        x1, y1, x2, y2 = bx, by, bx + bw, by + bh
        if (
            x1 < -0.001 * img_w
            or y1 < -0.001 * img_h
            or x2 > 1.001 * img_w
            or y2 > 1.001 * img_h
            or x2 <= 0.0
            or y2 <= 0.0
            or x1 >= img_w
            or y1 >= img_h
        ):
            stats["invalid_boxes"] += 1
            continue

        box = _clamp_xywh_to_yolo(
            x1,
            y1,
            x2 - x1,
            y2 - y1,
            img_w,
            img_h,
            unified_cls,
        )
        if box is None:
            stats["invalid_boxes"] += 1
            continue

        boxes_by_img_id[img_id].append(box)
        stats["kept_boxes"] += 1
        if unified_cls == 0:
            stats["kept_person_boxes"] += 1
        else:
            stats["kept_vehicle_boxes"] += 1

    boxes_by_filename: dict[str, list[BBox5]] = {}
    for img_id, img_info in img_by_id.items():
        if img_id in excluded_img_ids:
            continue
        pv_boxes = boxes_by_img_id.get(img_id)
        if not pv_boxes:
            stats["images_dropped_no_pv"] += 1
            continue
        fname = str(img_info["file_name"])
        boxes_by_filename[fname] = pv_boxes

    stats["images_kept"] = len(boxes_by_filename)
    return boxes_by_filename, stats


def _estimate_luma_bucket(image_path: str) -> int:
    """Compute a coarse 0..3 brightness bin for existing images, or -1 if unreadable."""
    p = Path(image_path)
    if not p.is_file():
        return -1
    try:
        with Image.open(p) as img:
            gray = img.convert("L").resize((32, 32))
            mean_luma = float(ImageStat.Stat(gray).mean[0])
    except Exception:
        return -1
    if mean_luma < 64.0:
        return 0
    if mean_luma < 128.0:
        return 1
    if mean_luma < 192.0:
        return 2
    return 3


def select_visdrone_diverse(
    records: list[V2Record],
    cap: int,
    seed: int = 42,
) -> list[V2Record]:
    """Deterministically select up to cap VisDrone records prioritizing multi-PV + brightness diversity."""
    if cap <= 0:
        return []
    if len(records) <= cap:
        return list(records)

    rng = random.Random(seed)
    tier1: list[V2Record] = []  # len(boxes) >= 3 and both person & vehicle
    tier2: list[V2Record] = []  # len(boxes) >= 3 or both person & vehicle
    tier3: list[V2Record] = []  # remaining

    for rec in sorted(records, key=lambda r: r.record_id):
        classes = {b[0] for b in rec.boxes}
        has_both = 0 in classes and 1 in classes
        is_dense = len(rec.boxes) >= 3
        if is_dense and has_both:
            tier1.append(rec)
        elif is_dense or has_both:
            tier2.append(rec)
        else:
            tier3.append(rec)

    selected: list[V2Record] = []
    for tier in (tier1, tier2, tier3):
        if len(selected) >= cap:
            break
        need = cap - len(selected)
        if len(tier) <= need:
            rng.shuffle(tier)
            selected.extend(tier)
            continue

        # Round-robin across brightness bins when available; single bin falls back to uniform shuffle
        by_bin: dict[int, list[V2Record]] = defaultdict(list)
        for rec in tier:
            by_bin[_estimate_luma_bucket(rec.image_path)].append(rec)

        bin_keys = sorted(by_bin)
        for bk in bin_keys:
            rng.shuffle(by_bin[bk])

        indices = {bk: 0 for bk in bin_keys}
        taken_tier = 0
        while taken_tier < need:
            progressed = False
            for bk in bin_keys:
                if taken_tier >= need:
                    break
                idx = indices[bk]
                if idx < len(by_bin[bk]):
                    selected.append(by_bin[bk][idx])
                    indices[bk] = idx + 1
                    taken_tier += 1
                    progressed = True
            if not progressed:
                break

    return selected


def global_dedup_and_cluster_v3(
    records: list[V2Record],
    max_hamming: int = 5,
) -> tuple[list[V2Record], dict[str, int]]:
    """Priority-resolved SHA-256 + 6-band LSH cross-source dhash dedup + within-source clustering."""
    prio_map = {src: idx for idx, src in enumerate(SOURCE_PRIORITY_V3)}
    unknown_prio = len(SOURCE_PRIORITY_V3)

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
    clip_groups: dict[str, list[int]] = defaultdict(list)
    for idx, rec in enumerate(surviving):
        if rec.base_stem:
            stem_groups[(rec.source, rec.base_stem)].append(idx)
        if rec.source == "plitterstreet" and rec.clip_key:
            clip_groups[rec.clip_key].append(idx)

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


def _find_coco_jsons(root: Path) -> list[Path]:
    """Return sorted valid COCO JSON paths under root."""
    if not root.is_dir():
        return []
    found: list[Path] = []
    for jp in sorted(root.rglob("*.json"), key=lambda p: str(p)):
        if jp.name.startswith(".") or "unofficial" in jp.name.lower():
            continue
        try:
            preview = json.loads(jp.read_text(encoding="utf-8"))
            if isinstance(preview, dict) and "images" in preview and "annotations" in preview:
                found.append(jp)
        except Exception:
            continue
    return found


def _select_uavvaste_coco_jsons(coco_jsons: list[Path]) -> list[Path]:
    """Prefer a single non-split annotation JSON; otherwise return split JSONs without duplicates."""
    non_split: list[Path] = []
    for jp in coco_jsons:
        parts_lower = {p.lower() for p in jp.parts}
        stem_lower = jp.stem.lower()
        is_split = any(
            m == stem_lower
            or f"_{m}" in stem_lower
            or f"{m}_" in stem_lower
            or m in parts_lower
            for m in _SPLIT_MARKERS
        )
        if not is_split:
            non_split.append(jp)

    if non_split:
        official = [jp for jp in non_split if jp.name == "annotations.json"]
        return [official[0]] if official else [non_split[0]]

    return coco_jsons


def _load_uavvaste_hf(
    raw_dir: Path,
) -> tuple[list[V2Record], dict[str, int], list[Path]]:
    """Load UAVVaste HF COCO or YOLO source without double-counting split JSONs."""
    source_root = raw_dir / "uavvaste_hf"
    stats: dict[str, int] = {
        "loaded_raw": 0,
        "after_rf_dedup": 0,
        "after_cap": 0,
        "empty_labels_skipped": 0,
        "corrupt_skipped": 0,
        "polygon_converted": 0,
        "invalid_label_lines": 0,
        "coco_excluded_boxes": 0,
        "coco_invalid_boxes": 0,
    }
    if not source_root.is_dir():
        return [], stats, []

    coco_jsons = _select_uavvaste_coco_jsons(_find_coco_jsons(source_root))
    if not coco_jsons:
        recs, yolo_stats = _load_coco_or_yolo_source(source_root, "uavvaste_hf", "uavhf")
        return recs, yolo_stats, []

    merged_boxes: dict[Path, list[BBox5]] = {}
    fallback_rel_map, fallback_name_map = _index_images_for_coco(source_root)
    for jp in coco_jsons:
        rel_map, name_map = _index_images_for_coco(jp.parent)
        boxes_by_name, c_stats = parse_coco_annotations(jp)
        stats["coco_excluded_boxes"] += c_stats["excluded_category_boxes"]
        stats["coco_invalid_boxes"] += c_stats["invalid_boxes"]
        for fname, boxes in boxes_by_name.items():
            resolved = _resolve_coco_image_path(fname, rel_map, name_map)
            if resolved is None:
                resolved = _resolve_coco_image_path(
                    fname, fallback_rel_map, fallback_name_map
                )
            if resolved is not None and resolved not in merged_boxes:
                merged_boxes[resolved] = list(boxes)

    records: list[V2Record] = []
    for idx, img_path in enumerate(sorted(merged_boxes, key=lambda p: str(p))):
        boxes = merged_boxes[img_path]
        if not boxes:
            stats["empty_labels_skipped"] += 1
            continue
        try:
            rec = _build_record_from_image(
                img_path=img_path,
                source="uavvaste_hf",
                record_id=f"uavhf_{idx:06d}",
                boxes=boxes,
            )
        except Exception:
            stats["corrupt_skipped"] += 1
            continue
        records.append(rec)

    stats["loaded_raw"] = len(records)
    stats["after_rf_dedup"] = len(records)
    stats["after_cap"] = len(records)
    return records, stats, coco_jsons


def _get_image_size(img_path: Path) -> tuple[int, int]:
    rgb = _load_transposed_rgb(img_path)
    try:
        return rgb.size
    finally:
        rgb.close()


def _load_visdrone_det(
    raw_dir: Path,
    cap: int,
    seed: int,
) -> tuple[list[V2Record], dict[str, int]]:
    """Load VisDrone-DET images and human-GT person/vehicle annotations."""
    source_root = raw_dir / "visdrone_det"
    stats: dict[str, int] = {
        "loaded_raw": 0,
        "after_cap": 0,
        "missing_labels_skipped": 0,
        "empty_labels_skipped": 0,
        "corrupt_skipped": 0,
        "skipped_boxes": 0,
    }
    if not source_root.is_dir():
        return [], stats

    txt_by_stem: dict[str, Path] = {}
    for txt_path in sorted(source_root.rglob("*.txt"), key=lambda p: str(p)):
        if not txt_path.name.startswith("."):
            txt_by_stem[txt_path.stem] = txt_path

    records: list[V2Record] = []
    for idx, img_path in enumerate(_iter_images_recursive(source_root)):
        candidates = (
            img_path.parent.parent / "annotations" / f"{img_path.stem}.txt",
            img_path.parent.parent / "labels" / f"{img_path.stem}.txt",
            img_path.with_suffix(".txt"),
            txt_by_stem.get(img_path.stem),
        )
        lbl_path = next((c for c in candidates if c is not None and c.is_file()), None)
        if lbl_path is None:
            stats["missing_labels_skipped"] += 1
            continue

        try:
            img_w, img_h = _get_image_size(img_path)
            lbl_text = lbl_path.read_text(encoding="utf-8", errors="replace")
            boxes, skipped = parse_visdrone_label(lbl_text, img_w, img_h)
            stats["skipped_boxes"] += skipped
            if not boxes:
                stats["empty_labels_skipped"] += 1
                continue
            rec = _build_record_from_image(
                img_path=img_path,
                source="visdrone_det",
                record_id=f"visdrone_{idx:06d}",
                boxes=boxes,
            )
        except Exception:
            stats["corrupt_skipped"] += 1
            continue
        records.append(rec)

    stats["loaded_raw"] = len(records)
    sampled = select_visdrone_diverse(records, cap=cap, seed=seed)
    stats["after_cap"] = len(sampled)
    return sampled, stats


def _load_exdark_hf(
    raw_dir: Path,
    cap: int,
    seed: int,
) -> tuple[list[V2Record], dict[str, int]]:
    """Load ExDark images excluding any image annotated with bottle or cup."""
    source_root = raw_dir / "exdark_hf"
    stats: dict[str, int] = {
        "loaded_raw": 0,
        "after_cap": 0,
        "missing_labels_skipped": 0,
        "excluded_bottle_cup_images": 0,
        "empty_labels_skipped": 0,
        "corrupt_skipped": 0,
        "skipped_boxes": 0,
    }
    if not source_root.is_dir():
        return [], stats

    txt_by_name: dict[str, Path] = {}
    txt_by_stem: dict[str, Path] = {}
    for txt_path in sorted(source_root.rglob("*.txt"), key=lambda p: str(p)):
        if txt_path.name.startswith("."):
            continue
        txt_by_name[txt_path.name] = txt_path
        txt_by_stem[txt_path.stem] = txt_path

    records: list[V2Record] = []
    for idx, img_path in enumerate(_iter_images_recursive(source_root)):
        candidates = (
            img_path.parent.parent / "Annots" / f"{img_path.name}.txt",
            img_path.parent.parent / "Annots" / img_path.parent.name / f"{img_path.name}.txt",
            img_path.parent.parent / "annotations" / f"{img_path.name}.txt",
            img_path.parent.parent / "labels" / f"{img_path.stem}.txt",
            img_path.with_name(f"{img_path.name}.txt"),
            img_path.with_suffix(".txt"),
            txt_by_name.get(f"{img_path.name}.txt"),
            txt_by_stem.get(img_path.stem),
        )
        lbl_path = next((c for c in candidates if c is not None and c.is_file()), None)
        if lbl_path is None:
            stats["missing_labels_skipped"] += 1
            continue

        try:
            img_w, img_h = _get_image_size(img_path)
            lbl_text = lbl_path.read_text(encoding="utf-8", errors="replace")
            boxes, exclude_img, skipped = parse_exdark_label(lbl_text, img_w, img_h)
            stats["skipped_boxes"] += skipped
            if exclude_img:
                stats["excluded_bottle_cup_images"] += 1
                continue
            if not boxes:
                stats["empty_labels_skipped"] += 1
                continue
            rec = _build_record_from_image(
                img_path=img_path,
                source="exdark_hf",
                record_id=f"exdark_{idx:06d}",
                boxes=boxes,
            )
        except Exception:
            stats["corrupt_skipped"] += 1
            continue
        records.append(rec)

    stats["loaded_raw"] = len(records)
    rng = random.Random(seed)
    sampled = _balanced_sample_uci_pv(records, cap, rng)
    stats["after_cap"] = len(sampled)
    return sampled, stats


def _load_coco_val2017(
    raw_dir: Path,
    cap: int,
    seed: int,
) -> tuple[list[V2Record], dict[str, int]]:
    """Load clean person/vehicle images from COCO val2017 excluding litter-adjacent items."""
    source_root = raw_dir / "coco_val2017"
    stats: dict[str, int] = {
        "loaded_raw": 0,
        "after_cap": 0,
        "missing_images_skipped": 0,
        "corrupt_skipped": 0,
    }
    if not source_root.is_dir():
        return [], stats

    coco_jsons = _find_coco_jsons(source_root)
    if not coco_jsons:
        return [], stats

    preferred = [jp for jp in coco_jsons if "instances_val2017" in jp.name.lower()]
    coco_json_path = preferred[0] if preferred else coco_jsons[0]

    boxes_by_name, c_stats = parse_coco_pv_filtered(coco_json_path)
    stats.update(c_stats)

    rel_map, name_map = _index_images_for_coco(source_root)
    json_rel_map, json_name_map = _index_images_for_coco(coco_json_path.parent)

    records: list[V2Record] = []
    for idx, fname in enumerate(sorted(boxes_by_name)):
        img_path = _resolve_coco_image_path(fname, json_rel_map, json_name_map)
        if img_path is None:
            img_path = _resolve_coco_image_path(fname, rel_map, name_map)
        if img_path is None:
            stats["missing_images_skipped"] += 1
            continue
        try:
            rec = _build_record_from_image(
                img_path=img_path,
                source="coco_val2017",
                record_id=f"cocoval_{idx:06d}",
                boxes=boxes_by_name[fname],
            )
        except Exception:
            stats["corrupt_skipped"] += 1
            continue
        records.append(rec)

    stats["loaded_raw"] = len(records)
    rng = random.Random(seed)
    sampled = _balanced_sample_uci_pv(records, cap, rng)
    stats["after_cap"] = len(sampled)
    return sampled, stats


def _resolve_coco_image_root_for_cutouts(
    coco_json: Path,
    allowed_paths: set[str],
    candidate_roots: list[Path],
) -> Path:
    """Choose the image_root under which COCO file_names resolve into allowed_paths."""
    try:
        data = json.loads(coco_json.read_text(encoding="utf-8"))
        sample_names = [
            str(img.get("file_name", ""))
            for img in data.get("images", [])[:50]
            if isinstance(img, dict) and img.get("file_name")
        ]
    except Exception:
        sample_names = []

    for root in candidate_roots:
        if not root.is_dir():
            continue
        for fname in sample_names:
            cand = root / fname
            if cand.is_file() and str(cand.resolve()) in allowed_paths:
                return root
    for root in candidate_roots:
        if root.is_dir():
            return root
    return coco_json.parent


def _extract_train_cutouts(
    raw_dir: Path,
    train_records: list[V2Record],
    uav_coco_jsons: list[Path],
) -> list[Cutout]:
    """Extract polygon litter cutouts strictly from train-split TACO & UAVVaste images."""
    allowed_train_paths = {
        str(Path(r.image_path).resolve())
        for r in train_records
        if r.source in {"taco_kaggle", "uavvaste_hf"}
    }
    if not allowed_train_paths:
        return []

    cutouts: list[Cutout] = []
    taco_json = raw_dir / "taco_kaggle" / "data" / "annotations.json"
    if taco_json.is_file():
        cutouts.extend(
            extract_coco_polygon_cutouts(
                coco_json_path=taco_json,
                image_root=taco_json.parent,
                allowed_image_paths=allowed_train_paths,
            )
        )

    uav_root = raw_dir / "uavvaste_hf"
    for uav_json in uav_coco_jsons:
        if not uav_json.is_file():
            continue
        img_root = _resolve_coco_image_root_for_cutouts(
            uav_json,
            allowed_train_paths,
            [uav_json.parent, uav_root, uav_root / "images"],
        )
        cutouts.extend(
            extract_coco_polygon_cutouts(
                coco_json_path=uav_json,
                image_root=img_root,
                allowed_image_paths=allowed_train_paths,
            )
        )

    return cutouts


def _scan_exported_split_stats(
    out_dir: Path,
) -> tuple[dict[str, int], dict[str, dict[str, int]], dict[str, dict[str, int]], dict[str, int], dict[str, dict[str, int]], list[BBox5], int]:
    """Compute exact post-export (including synthetic) split counts and verify val/test purity."""
    split_image_counts: dict[str, int] = {}
    split_class_box_counts: dict[str, dict[str, int]] = {}
    split_image_with_class_counts: dict[str, dict[str, int]] = {}
    split_empty_bg_counts: dict[str, int] = {}
    split_litter_size_buckets: dict[str, dict[str, int]] = {}
    total_litter_boxes: list[BBox5] = []
    val_test_synthetic_count = 0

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
            if split_name in ("val", "test") and img_p.stem.startswith(("syn_ctx_", "syn_env_")):
                val_test_synthetic_count += 1
            lbl_p = lbl_dir / f"{img_p.stem}.txt"
            boxes: list[BBox5] = []
            if lbl_p.is_file():
                for line in lbl_p.read_text(encoding="utf-8").splitlines():
                    parts = line.strip().split()
                    if len(parts) != 5:
                        continue
                    cls_id = int(parts[0])
                    box = (
                        cls_id,
                        float(parts[1]),
                        float(parts[2]),
                        float(parts[3]),
                        float(parts[4]),
                    )
                    boxes.append(box)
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

    if val_test_synthetic_count != 0:
        raise AssertionError(
            f"Synthetic leakage detected in val/test: {val_test_synthetic_count} files"
        )

    return (
        split_image_counts,
        split_class_box_counts,
        split_image_with_class_counts,
        split_empty_bg_counts,
        split_litter_size_buckets,
        total_litter_boxes,
        val_test_synthetic_count,
    )


def _build_manifest_v3(
    splits: dict[str, list[V2Record]],
    out_dir: Path,
    args: argparse.Namespace,
    source_load_stats: dict[str, dict[str, int]],
    dedup_stats: dict[str, int],
    litter_autolabel_stats: dict[str, int],
    uci_autolabel_stats: dict[str, int],
    synthetic_stats: dict[str, object],
) -> dict[str, object]:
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
        val_test_synthetic_count,
    ) = _scan_exported_split_stats(out_dir)

    combined_autolabel = {
        k: litter_autolabel_stats[k] + uci_autolabel_stats[k]
        for k in litter_autolabel_stats
    }

    return {
        "seed": args.seed,
        "conf_thresh": args.conf,
        "max_side": args.max_side,
        "sources_final_real_counts": dict(sorted(real_source_counts.items())),
        "real_split_image_counts": real_split_image_counts,
        "source_load_stats": source_load_stats,
        "dedup_stats": dedup_stats,
        "autolabel_stats": {
            "total": combined_autolabel,
            "litter_sources": litter_autolabel_stats,
            "uci_no_garbage_all_candidates": uci_autolabel_stats,
        },
        "synthetic_stats": synthetic_stats,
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build leakage-free Dataset v3 for litter-edge-ml."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("/Volumes/T7/hobbies/litter-edge-ml/data/raw_datasets"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/Volumes/T7/hobbies/litter-edge-ml/data/datasets/v3"),
    )
    parser.add_argument(
        "--yaml-out",
        type=Path,
        default=Path("/Volumes/T7/hobbies/litter-edge-ml/configs/dataset_v3.yaml"),
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("/Volumes/T7/hobbies/litter-edge-ml/models/yolo26n.pt"),
    )
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--conf", type=float, default=0.40)
    parser.add_argument("--max-side", type=int, default=1280)
    parser.add_argument("--batch-infer", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cap-plitter", type=int, default=2500)
    parser.add_argument("--cap-waste-yolo", type=int, default=1500)
    parser.add_argument("--cap-garbage6", type=int, default=1000)
    parser.add_argument("--cap-garbage7", type=int, default=1000)
    parser.add_argument("--cap-visdrone", type=int, default=1000)
    parser.add_argument("--cap-exdark", type=int, default=1000)
    parser.add_argument("--cap-coco-val", type=int, default=900)
    parser.add_argument("--cap-uci-pv", type=int, default=700)
    parser.add_argument("--cap-uci-bg", type=int, default=250)
    parser.add_argument("--syn-contextual", type=int, default=2000)
    parser.add_argument("--syn-env-aug", type=int, default=600)
    parser.add_argument("--skip-synthetic", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    from ultralytics import YOLO

    args = parse_args(argv)
    raw_dir = args.raw_dir.resolve()
    out_dir = args.out_dir.resolve()
    yaml_out = args.yaml_out.resolve()

    source_load_stats: dict[str, dict[str, int]] = {}
    all_candidates: list[V2Record] = []

    # 1. Real litter sources
    uav_recs, uav_stats, uav_coco_jsons = _load_uavvaste_hf(raw_dir)
    source_load_stats["uavvaste_hf"] = uav_stats
    all_candidates.extend(uav_recs)

    pl_recs, pl_stats = _load_plitterstreet(
        raw_dir, cap=args.cap_plitter, seed=args.seed
    )
    source_load_stats["plitterstreet"] = pl_stats
    all_candidates.extend(pl_recs)

    taco_recs, taco_stats = _load_coco_or_yolo_source(
        raw_dir / "taco_kaggle", "taco_kaggle", "taco"
    )
    source_load_stats["taco_kaggle"] = taco_stats
    all_candidates.extend(taco_recs)

    dt_recs, dt_stats = _load_yolo_source(
        raw_dir / "Domestic Trash.v1i.yolo26",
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
        raw_dir / "waste_detection_yolo",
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
        raw_dir / "garbage_dataset_plusyaml" / "Garbage_dataset_PlusYaml",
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
        raw_dir / "garbage_detection_6cls" / "GARBAGE CLASSIFICATION",
        "garbage_detection_6cls",
        "g6",
        skip_empty_labels=True,
        dedup_rf=True,
        cap=args.cap_garbage6,
        seed=args.seed,
    )
    source_load_stats["garbage_detection_6cls"] = g6_stats
    all_candidates.extend(g6_recs)

    # 2. Human-GT person/vehicle sources (no stock YOLO auto-labeling)
    vd_recs, vd_stats = _load_visdrone_det(
        raw_dir, cap=args.cap_visdrone, seed=args.seed
    )
    source_load_stats["visdrone_det"] = vd_stats
    all_candidates.extend(vd_recs)

    ex_recs, ex_stats = _load_exdark_hf(
        raw_dir, cap=args.cap_exdark, seed=args.seed
    )
    source_load_stats["exdark_hf"] = ex_stats
    all_candidates.extend(ex_recs)

    coco_recs, coco_stats = _load_coco_val2017(
        raw_dir, cap=args.cap_coco_val, seed=args.seed
    )
    source_load_stats["coco_val2017"] = coco_stats
    all_candidates.extend(coco_recs)

    # 3. UCI no-garbage: auto-label to separate PV carriers vs clean empty backgrounds
    model = YOLO(str(args.model))
    uci_recs, uci_stats = _load_uci_no_garbage(raw_dir)
    uci_autolabel_stats = _run_batch_autolabel_v2(
        uci_recs,
        model=model,
        device=args.device,
        conf_thresh=args.conf,
        batch_size=args.batch_infer,
        max_side=args.max_side,
    )
    pv_candidates = [r for r in uci_recs if len(r.boxes) > 0]
    bg_candidates = [r for r in uci_recs if len(r.boxes) == 0]
    rng = random.Random(args.seed)
    sampled_pv = _balanced_sample_uci_pv(pv_candidates, args.cap_uci_pv, rng)
    bg_pool = sorted(bg_candidates, key=lambda r: r.record_id)
    rng.shuffle(bg_pool)
    sampled_bg = bg_pool[: max(0, args.cap_uci_bg)]
    uci_stats["sampled_pv"] = len(sampled_pv)
    uci_stats["sampled_bg"] = len(sampled_bg)
    source_load_stats["uci_no_garbage"] = uci_stats
    all_candidates.extend(sampled_pv)
    all_candidates.extend(sampled_bg)

    # 4. Global dedup & cluster across all real records
    surviving_records, dedup_stats = global_dedup_and_cluster_v3(
        all_candidates, max_hamming=5
    )

    # 5. Auto-label ONLY litter sources (never HUMAN_GT_PV_SOURCES or uci_no_garbage)
    skip_autolabel = HUMAN_GT_PV_SOURCES | {"uci_no_garbage"}
    litter_to_autolabel = [
        r for r in surviving_records if r.source not in skip_autolabel
    ]
    litter_autolabel_stats = _run_batch_autolabel_v2(
        litter_to_autolabel,
        model=model,
        device=args.device,
        conf_thresh=args.conf,
        batch_size=args.batch_infer,
        max_side=args.max_side,
    )

    # 6. Leakage-free 80/10/10 split + verification
    splits = stratified_group_split_v2(
        surviving_records, ratios=(0.8, 0.1, 0.1), seed=args.seed
    )
    verify_no_leakage_v2(splits)

    # 7. Export all real train/val/test images & labels
    _export_splits_v2(splits, out_dir, max_side=args.max_side)

    # 8. Synthetic generation strictly into train/
    if args.skip_synthetic:
        synthetic_stats: dict[str, object] = {
            "skipped": True,
            "cutouts_extracted": 0,
            "contextual_generated": 0,
            "env_aug_generated": 0,
            "total_pasted_boxes": 0,
            "effect_counts": {},
        }
    else:
        cutouts = _extract_train_cutouts(raw_dir, splits["train"], uav_coco_jsons)
        syn_stats = generate_synthetic_train_split(
            train_img_dir=out_dir / "images" / "train",
            train_lbl_dir=out_dir / "labels" / "train",
            cutouts=cutouts,
            pv_bg_sources={"visdrone_det", "exdark_hf", "coco_val2017", "uci_no_garbage"},
            real_litter_sources={
                "taco_kaggle",
                "uavvaste_hf",
                "plitterstreet",
                "domestic_trash",
                "waste_detection_yolo",
            },
            num_contextual=args.syn_contextual,
            num_env_aug=args.syn_env_aug,
            seed=args.seed,
        )
        synthetic_stats = {
            "skipped": False,
            "cutouts_extracted": len(cutouts),
            **syn_stats,
        }

    # 9. Save manifest_v3.json and dataset_v3.yaml
    manifest = _build_manifest_v3(
        splits=splits,
        out_dir=out_dir,
        args=args,
        source_load_stats=source_load_stats,
        dedup_stats=dedup_stats,
        litter_autolabel_stats=litter_autolabel_stats,
        uci_autolabel_stats=uci_autolabel_stats,
        synthetic_stats=synthetic_stats,
    )
    (out_dir / "manifest_v3.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    _write_dataset_yaml(yaml_out, out_dir)

    print(
        f"Dataset v3 built at {out_dir}: "
        f"train={manifest['split_image_counts']['train']} "
        f"(real={manifest['real_split_image_counts']['train']}), "
        f"val={manifest['split_image_counts']['val']}, "
        f"test={manifest['split_image_counts']['test']}, "
        f"groups={manifest['group_count']}"
    )


if __name__ == "__main__":  # pragma: no cover
    main()
