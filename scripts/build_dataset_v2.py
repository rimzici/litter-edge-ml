"""Build Dataset v2: multi-source litter + person/vehicle + clean negative dataset
with Roboflow stem dedup, LSH global cross-source dhash dedup/clustering,
COCO & polygon-to-bbox parsing, stock yolo26n.pt auto-labeling, and leakage-free
stratified group splitting.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import re
import shutil
import statistics
import sys
from typing import Iterable

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_dataset_v1 import (  # noqa: E402
    BBox5,
    CLASS_NAMES,
    Det6,
    Record,
    _allocate_stratum_counts,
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
    hamming_distance,
    merge_and_filter_autolabels,
    remap_litter_boxes,
)

ALLOWED_IMAGE_EXTS: set[str] = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SOURCE_PRIORITY: list[str] = [
    "uavvaste_zenodo",
    "plitterstreet",
    "taco_kaggle",
    "domestic_trash",
    "waste_detection_yolo",
    "garbage_dataset_plusyaml",
    "garbage_detection_6cls",
    "uci_no_garbage",
]
PLITTER_EXCLUDE_CATEGORIES: set[str] = {"trash bin", "trash_bin", "bin"}

_STRIP_EXTS: set[str] = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".txt"}
_RF_SUFFIX_RE = re.compile(r"\.rf\.[0-9a-fA-F]+$", re.IGNORECASE)
_EXT_TAG_RE = re.compile(r"_(?:jpg|jpeg|png|bmp|webp)$", re.IGNORECASE)
_TRAILING_FRAME_RE = re.compile(r"_(\d+)$")

try:
    _RESAMPLE_LANCZOS = Image.Resampling.LANCZOS
except AttributeError:  # pragma: no cover - Pillow < 9.1 fallback
    _RESAMPLE_LANCZOS = Image.LANCZOS


@dataclass
class V2Record:
    record_id: str
    source: str
    image_path: str
    sha256: str
    dhash: int
    boxes: list[BBox5]
    base_stem: str
    clip_key: str = ""
    width: int = 0
    height: int = 0
    group_id: str = ""
    has_litter: bool = False
    has_pv: bool = False


def canonical_base_stem(filename: str) -> str:
    """Normalize image/label filename to a canonical base stem without Roboflow tags."""
    name = Path(filename).name
    p = Path(name)
    s = p.stem if p.suffix.lower() in _STRIP_EXTS else name
    s = _RF_SUFFIX_RE.sub("", s)
    s = _EXT_TAG_RE.sub("", s)
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def extract_plitter_clip_key(filename: str) -> str:
    """Extract normalized clip key from a PLitterStreet frame filename."""
    name = Path(filename).name
    p = Path(name)
    s = p.stem if p.suffix.lower() in _STRIP_EXTS else name
    s = _TRAILING_FRAME_RE.sub("", s)
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def parse_yolo_or_polygon_label(text: str) -> tuple[list[BBox5], int, int]:
    """Parse YOLO bbox or segmentation polygon label text into normalized 5-tuples."""
    valid_boxes: list[BBox5] = []
    polygon_converted = 0
    invalid = 0

    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        tokens = stripped.split()
        if not tokens:
            continue

        cls_tok = tokens[0]
        if not (cls_tok.isascii() and cls_tok.isdigit()):
            invalid += 1
            continue
        cls_id = int(cls_tok)
        if cls_id < 0:
            invalid += 1
            continue

        if len(tokens) == 5:
            try:
                cx = float(tokens[1])
                cy = float(tokens[2])
                w = float(tokens[3])
                h = float(tokens[4])
            except ValueError:
                invalid += 1
                continue
            if not _is_valid_box_coords(cx, cy, w, h):
                invalid += 1
                continue
            valid_boxes.append((cls_id, cx, cy, w, h))
        elif len(tokens) >= 7 and len(tokens) % 2 == 1:
            try:
                coords = [float(t) for t in tokens[1:]]
            except ValueError:
                invalid += 1
                continue
            if not all(math.isfinite(v) for v in coords):
                invalid += 1
                continue
            xs = [min(1.0, max(0.0, coords[i])) for i in range(0, len(coords), 2)]
            ys = [min(1.0, max(0.0, coords[i])) for i in range(1, len(coords), 2)]
            x1, x2 = min(xs), max(xs)
            y1, y2 = min(ys), max(ys)
            w = x2 - x1
            h = y2 - y1
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            if w > 0.0 and h > 0.0 and _is_valid_box_coords(cx, cy, w, h):
                valid_boxes.append((cls_id, cx, cy, w, h))
                polygon_converted += 1
            else:
                invalid += 1
        else:
            invalid += 1

    return valid_boxes, polygon_converted, invalid


def parse_coco_annotations(
    coco_json_path: Path,
    exclude_category_names: set[str] | None = None,
) -> tuple[dict[str, list[BBox5]], dict[str, int]]:
    """Parse COCO JSON annotations into normalized litter (class 2) YOLO boxes."""
    data = json.loads(coco_json_path.read_text(encoding="utf-8"))
    excluded = {c.lower().strip() for c in (exclude_category_names or set())}

    cat_names: dict[int, str] = {}
    for cat in data.get("categories", []):
        if "id" in cat:
            cat_names[int(cat["id"])] = str(cat.get("name", "")).lower().strip()

    images_list = data.get("images", [])
    img_by_id: dict[int, dict] = {}
    for img in images_list:
        if "id" in img and "file_name" in img:
            img_by_id[int(img["id"])] = img

    boxes_by_filename: dict[str, list[BBox5]] = {}
    stats: dict[str, int] = {
        "kept_boxes": 0,
        "excluded_category_boxes": 0,
        "invalid_boxes": 0,
        "images_total": len(images_list),
        "images_with_boxes": 0,
    }

    for ann in data.get("annotations", []):
        cat_id = ann.get("category_id")
        if cat_id is not None and cat_names.get(int(cat_id), "") in excluded:
            stats["excluded_category_boxes"] += 1
            continue

        img_id = ann.get("image_id")
        if img_id is None or int(img_id) not in img_by_id:
            stats["invalid_boxes"] += 1
            continue

        img_info = img_by_id[int(img_id)]
        raw_w = img_info.get("width")
        raw_h = img_info.get("height")
        try:
            W = float(raw_w)
            H = float(raw_h)
        except (TypeError, ValueError):
            stats["invalid_boxes"] += 1
            continue
        if not (math.isfinite(W) and math.isfinite(H) and W > 0.0 and H > 0.0):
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
            x1 < -0.001 * W
            or y1 < -0.001 * H
            or x2 > 1.001 * W
            or y2 > 1.001 * H
            or x2 <= 0.0
            or y2 <= 0.0
            or x1 >= W
            or y1 >= H
        ):
            stats["invalid_boxes"] += 1
            continue

        x1 = max(0.0, min(W, x1))
        y1 = max(0.0, min(H, y1))
        x2 = max(0.0, min(W, x2))
        y2 = max(0.0, min(H, y2))

        nw = (x2 - x1) / W
        nh = (y2 - y1) / H
        ncx = (x1 + x2) / (2.0 * W)
        ncy = (y1 + y2) / (2.0 * H)
        if not _is_valid_box_coords(ncx, ncy, nw, nh):
            stats["invalid_boxes"] += 1
            continue

        fname = str(img_info["file_name"])
        boxes_by_filename.setdefault(fname, []).append((2, ncx, ncy, nw, nh))
        stats["kept_boxes"] += 1

    stats["images_with_boxes"] = len(boxes_by_filename)
    return boxes_by_filename, stats


def resize_max_side(pil_img: Image.Image, max_side: int = 1280) -> Image.Image:
    """Downscale image preserving aspect ratio so max(width, height) == max_side."""
    w, h = pil_img.size
    if max(w, h) <= max_side:
        return pil_img
    scale = max_side / float(max(w, h))
    if w >= h:
        new_w = max_side
        new_h = max(1, round(h * scale))
    else:
        new_h = max_side
        new_w = max(1, round(w * scale))
    return pil_img.resize((new_w, new_h), resample=_RESAMPLE_LANCZOS)


def deduplicate_rf_within_source(
    records: list[V2Record],
) -> tuple[list[V2Record], int]:
    """Keep 1 best record per canonical base_stem within a Roboflow-augmented source."""
    grouped: dict[str, list[V2Record]] = defaultdict(list)
    for rec in records:
        key = rec.base_stem or f"__id_{rec.record_id}"
        grouped[key].append(rec)

    kept: list[V2Record] = []
    for key in sorted(grouped):
        best = max(
            grouped[key],
            key=lambda r: (r.width * r.height, len(r.boxes), r.record_id),
        )
        kept.append(best)

    kept.sort(key=lambda r: r.record_id)
    dropped_count = len(records) - len(kept)
    return kept, dropped_count


def _dhash_band_specs(max_hamming: int) -> list[tuple[int, int]]:
    if max_hamming < 0:
        return []
    num_bands = min(64, max_hamming + 1)
    base_w, rem = divmod(64, num_bands)
    specs: list[tuple[int, int]] = []
    shift = 0
    for idx in range(num_bands):
        width = base_w + (1 if idx < rem else 0)
        mask = (1 << width) - 1
        specs.append((shift, mask))
        shift += width
    return specs


def global_dedup_and_cluster(
    records: list[V2Record],
    max_hamming: int = 5,
) -> tuple[list[V2Record], dict[str, int]]:
    """Deduplicate exact sha256 and cross-source near-dups by priority, then cluster same-source groups."""
    prio_map = {src: idx for idx, src in enumerate(SOURCE_PRIORITY)}
    unknown_prio = len(SOURCE_PRIORITY)

    def _sort_key(rec: V2Record) -> tuple[int, str, str]:
        return (prio_map.get(rec.source, unknown_prio), rec.source, rec.record_id)

    ordered = sorted(records, key=_sort_key)

    # Pass 1: exact SHA-256 deduplication in priority order
    seen_sha: set[str] = set()
    after_sha: list[V2Record] = []
    dropped_exact_sha256 = 0
    for rec in ordered:
        if rec.sha256 in seen_sha:
            dropped_exact_sha256 += 1
            continue
        seen_sha.add(rec.sha256)
        after_sha.append(rec)

    # Pass 2: cross-source dhash deduplication via multi-band LSH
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

    # Pass 3: within-source Union-Find clustering (LSH dhash, base_stem, plitter clip_key)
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


def sample_by_small_object_priority(
    records: list[V2Record],
    cap: int,
    seed: int = 42,
) -> list[V2Record]:
    """Sample up to cap records, prioritizing 70% small/dense litter and 30% uniform diversity."""
    if cap <= 0:
        return []
    if len(records) <= cap:
        return list(records)

    def _score(rec: V2Record) -> tuple[float, int, str]:
        litter_areas = [w * h for cls_id, _, _, w, h in rec.boxes if cls_id == 2]
        median_area = statistics.median(litter_areas) if litter_areas else float("inf")
        return (median_area, -len(litter_areas), rec.record_id)

    ranked = sorted(records, key=_score)
    top_n = int(cap * 0.7)
    top_selected = ranked[:top_n]
    remaining_needed = cap - len(top_selected)
    rest = ranked[top_n:]
    rng = random.Random(seed)
    rest_selected = rng.sample(rest, remaining_needed) if remaining_needed > 0 else []
    return top_selected + rest_selected


def _plitter_frame_sort_key(rec: V2Record) -> tuple[int, str, str]:
    stem = Path(rec.image_path).stem
    match = _TRAILING_FRAME_RE.search(stem)
    frame_num = int(match.group(1)) if match else 0
    return (frame_num, Path(rec.image_path).name, rec.record_id)


def sample_plitter_across_clips(
    records: list[V2Record],
    cap: int,
    seed: int = 42,
) -> list[V2Record]:
    """Sample up to cap PLitterStreet records evenly strided across all clips."""
    if cap <= 0:
        return []
    if len(records) <= cap:
        return list(records)

    clips: dict[str, list[V2Record]] = defaultdict(list)
    for rec in records:
        key = rec.clip_key or rec.record_id
        clips[key].append(rec)

    sorted_clip_keys = sorted(clips)
    for key in sorted_clip_keys:
        clips[key].sort(key=_plitter_frame_sort_key)

    rng = random.Random(seed)
    num_clips = len(sorted_clip_keys)

    if num_clips > cap:
        chosen_keys = sorted(rng.sample(sorted_clip_keys, cap))
        return [clips[k][len(clips[k]) // 2] for k in chosen_keys]

    # Give each clip at least 1 frame, then distribute remainder proportionally to clip size
    alloc: dict[str, int] = {k: 1 for k in sorted_clip_keys}
    remaining = cap - num_clips
    if remaining > 0:
        surplus = {k: len(clips[k]) - 1 for k in sorted_clip_keys}
        total_surplus = sum(surplus.values())
        if total_surplus > 0:
            raw_add = {
                k: (remaining * surplus[k]) / float(total_surplus)
                for k in sorted_clip_keys
            }
            for k in sorted_clip_keys:
                add = min(surplus[k], int(math.floor(raw_add[k])))
                alloc[k] += add
                remaining -= add

            if remaining > 0:
                order = sorted(
                    sorted_clip_keys,
                    key=lambda k: (-(raw_add[k] - math.floor(raw_add[k])), k),
                )
                while remaining > 0:
                    progressed = False
                    for k in order:
                        if remaining <= 0:
                            break
                        if alloc[k] < len(clips[k]):
                            alloc[k] += 1
                            remaining -= 1
                            progressed = True
                    if not progressed:
                        break

    selected: list[V2Record] = []
    for k in sorted_clip_keys:
        frames = clips[k]
        m = len(frames)
        take = min(m, alloc[k])
        if take >= m:
            selected.extend(frames)
        elif take == 1:
            selected.append(frames[m // 2])
        else:
            indices = [round(i * (m - 1) / (take - 1)) for i in range(take)]
            selected.extend(frames[idx] for idx in indices)

    return selected


def stratified_group_split_v2(
    records: list[V2Record],
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 42,
) -> dict[str, list[V2Record]]:
    """Split V2Records by group_id, stratified by (source, has_litter, has_pv)."""
    groups: dict[str, list[V2Record]] = defaultdict(list)
    for rec in records:
        gid = rec.group_id or rec.record_id
        rec.group_id = gid
        groups[gid].append(rec)

    strata: dict[tuple[str, bool, bool], list[str]] = defaultdict(list)
    for gid, grp_recs in groups.items():
        primary_source = min(r.source for r in grp_recs)
        has_litter = any(
            r.has_litter or any(b[0] == 2 for b in r.boxes) for r in grp_recs
        )
        has_pv = any(
            r.has_pv or any(b[0] in (0, 1) for b in r.boxes) for r in grp_recs
        )
        strata[(primary_source, has_litter, has_pv)].append(gid)

    rng = random.Random(seed)
    splits: dict[str, list[V2Record]] = {"train": [], "val": [], "test": []}

    for stratum_key in sorted(strata):
        gids = sorted(strata[stratum_key])
        rng.shuffle(gids)
        n_train, n_val, n_test = _allocate_stratum_counts(len(gids), ratios)

        for gid in gids[:n_train]:
            splits["train"].extend(groups[gid])
        for gid in gids[n_train : n_train + n_val]:
            splits["val"].extend(groups[gid])
        for gid in gids[n_train + n_val : n_train + n_val + n_test]:
            splits["test"].extend(groups[gid])

    return splits


def verify_no_leakage_v2(splits: dict[str, list[V2Record]]) -> None:
    """Assert zero cross-split sha256, group_id, base_stem, plitter clip_key, and valid boxes."""
    sha_to_split: dict[str, str] = {}
    group_to_split: dict[str, str] = {}
    stem_to_split: dict[tuple[str, str], str] = {}
    plitter_clip_to_split: dict[str, str] = {}

    for split_name, recs in splits.items():
        for rec in recs:
            prev_sha = sha_to_split.get(rec.sha256)
            if prev_sha is not None and prev_sha != split_name:
                raise AssertionError(
                    f"SHA256 leakage detected: {rec.sha256} in {prev_sha} and {split_name}"
                )
            sha_to_split[rec.sha256] = split_name

            if not rec.group_id:
                raise AssertionError(
                    f"Record {rec.record_id} in {split_name} has empty group_id"
                )
            prev_grp = group_to_split.get(rec.group_id)
            if prev_grp is not None and prev_grp != split_name:
                raise AssertionError(
                    f"Group leakage detected: {rec.group_id} in {prev_grp} and {split_name}"
                )
            group_to_split[rec.group_id] = split_name

            if rec.base_stem:
                stem_key = (rec.source, rec.base_stem)
                prev_stem = stem_to_split.get(stem_key)
                if prev_stem is not None and prev_stem != split_name:
                    raise AssertionError(
                        f"Base stem leakage detected: {stem_key} in {prev_stem} and {split_name}"
                    )
                stem_to_split[stem_key] = split_name

            if rec.source == "plitterstreet" and rec.clip_key:
                prev_clip = plitter_clip_to_split.get(rec.clip_key)
                if prev_clip is not None and prev_clip != split_name:
                    raise AssertionError(
                        f"PLitterStreet clip_key leakage detected: {rec.clip_key} "
                        f"in {prev_clip} and {split_name}"
                    )
                plitter_clip_to_split[rec.clip_key] = split_name

            for box in rec.boxes:
                if len(box) != 5:
                    raise AssertionError(
                        f"Invalid box tuple length in {rec.record_id}: {box}"
                    )
                cls_id, cx, cy, w, h = box
                if (
                    isinstance(cls_id, bool)
                    or not isinstance(cls_id, int)
                    or cls_id not in CLASS_NAMES
                ):
                    raise AssertionError(
                        f"Invalid class_id {cls_id!r} in {rec.record_id}"
                    )
                if not _is_valid_box_coords(cx, cy, w, h):
                    raise AssertionError(
                        f"Out-of-bounds or non-finite box {box} in {rec.record_id}"
                    )


def _iter_images_recursive(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    return sorted(
        (
            p
            for p in root.rglob("*")
            if p.is_file()
            and not p.name.startswith(".")
            and p.suffix.lower() in ALLOWED_IMAGE_EXTS
        ),
        key=lambda p: str(p),
    )


def _build_record_from_image(
    img_path: Path,
    source: str,
    record_id: str,
    boxes: list[BBox5],
    clip_key: str = "",
) -> V2Record:
    sha = _compute_sha256(img_path)
    rgb = _load_transposed_rgb(img_path)
    try:
        width, height = rgb.size
        dhash_val = compute_dhash(rgb)
    finally:
        rgb.close()
    return V2Record(
        record_id=record_id,
        source=source,
        image_path=str(img_path),
        sha256=sha,
        dhash=dhash_val,
        boxes=boxes,
        base_stem=canonical_base_stem(img_path.name),
        clip_key=clip_key,
        width=width,
        height=height,
        has_litter=any(b[0] == 2 for b in boxes),
        has_pv=any(b[0] in (0, 1) for b in boxes),
    )


def _index_images_for_coco(
    img_root: Path,
) -> tuple[dict[str, Path], dict[str, Path | None]]:
    rel_map: dict[str, Path] = {}
    name_map: dict[str, Path | None] = {}
    for p in _iter_images_recursive(img_root):
        rel = p.relative_to(img_root).as_posix()
        rel_map[rel] = p
        if p.name not in name_map:
            name_map[p.name] = p
        else:
            name_map[p.name] = None  # ambiguous basename
    return rel_map, name_map


def _resolve_coco_image_path(
    file_name: str,
    rel_map: dict[str, Path],
    name_map: dict[str, Path | None],
) -> Path | None:
    norm = file_name.replace("\\", "/").lstrip("./")
    if norm in rel_map:
        return rel_map[norm]
    base = Path(norm).name
    return name_map.get(base)


def _load_yolo_source(
    source_root: Path,
    source_name: str,
    id_prefix: str,
    skip_empty_labels: bool,
    dedup_rf: bool,
    cap: int | None,
    seed: int,
    subdirs: tuple[str, ...] | None = ("train", "valid", "test"),
) -> tuple[list[V2Record], dict[str, int]]:
    stats: dict[str, int] = {
        "loaded_raw": 0,
        "after_rf_dedup": 0,
        "after_cap": 0,
        "rf_dups_dropped": 0,
        "empty_labels_skipped": 0,
        "missing_labels_skipped": 0,
        "corrupt_skipped": 0,
        "polygon_converted": 0,
        "invalid_label_lines": 0,
    }
    if not source_root.is_dir():
        return [], stats

    pairs: list[tuple[Path, Path | None, str]] = []
    if subdirs:
        for sub in subdirs:
            img_dir = source_root / sub / "images"
            lbl_dir = source_root / sub / "labels"
            if not img_dir.is_dir():
                continue
            for img_path in sorted(img_dir.iterdir(), key=lambda p: p.name):
                if (
                    not img_path.is_file()
                    or img_path.name.startswith(".")
                    or img_path.suffix.lower() not in ALLOWED_IMAGE_EXTS
                ):
                    continue
                lbl_path = lbl_dir / f"{img_path.stem}.txt"
                pairs.append((img_path, lbl_path if lbl_path.is_file() else None, sub))
    else:
        txt_by_stem: dict[str, Path] = {}
        for txt_path in sorted(source_root.rglob("*.txt"), key=lambda p: str(p)):
            if not txt_path.name.startswith("."):
                txt_by_stem[txt_path.stem] = txt_path
        for img_path in _iter_images_recursive(source_root):
            candidate_same_dir = img_path.with_suffix(".txt")
            candidate_labels_dir = img_path.parent.parent / "labels" / f"{img_path.stem}.txt"
            if candidate_same_dir.is_file():
                lbl_path: Path | None = candidate_same_dir
            elif candidate_labels_dir.is_file():
                lbl_path = candidate_labels_dir
            else:
                lbl_path = txt_by_stem.get(img_path.stem)
            pairs.append((img_path, lbl_path, "all"))

    records: list[V2Record] = []
    for idx, (img_path, lbl_path, sub) in enumerate(pairs):
        if lbl_path is None or not lbl_path.is_file():
            stats["missing_labels_skipped"] += 1
            continue
        try:
            lbl_text = lbl_path.read_text(encoding="utf-8", errors="replace")
            parsed_boxes, poly_cnt, invalid_cnt = parse_yolo_or_polygon_label(lbl_text)
        except Exception:
            stats["corrupt_skipped"] += 1
            continue

        stats["polygon_converted"] += poly_cnt
        stats["invalid_label_lines"] += invalid_cnt
        litter_boxes = remap_litter_boxes(parsed_boxes)

        if skip_empty_labels and not litter_boxes:
            stats["empty_labels_skipped"] += 1
            continue

        try:
            rec = _build_record_from_image(
                img_path=img_path,
                source=source_name,
                record_id=f"{id_prefix}_{sub}_{idx:06d}",
                boxes=litter_boxes,
            )
        except Exception:
            stats["corrupt_skipped"] += 1
            continue
        records.append(rec)

    stats["loaded_raw"] = len(records)
    if dedup_rf and records:
        records, dropped_rf = deduplicate_rf_within_source(records)
        stats["rf_dups_dropped"] = dropped_rf
    stats["after_rf_dedup"] = len(records)

    if cap is not None and len(records) > cap:
        records = sample_by_small_object_priority(records, cap=cap, seed=seed)
    stats["after_cap"] = len(records)
    return records, stats


def _load_coco_or_yolo_source(
    source_root: Path,
    source_name: str,
    id_prefix: str,
    exclude_categories: set[str] | None = None,
) -> tuple[list[V2Record], dict[str, int]]:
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
        return [], stats

    coco_jsons: list[Path] = []
    for jp in sorted(source_root.rglob("*.json"), key=lambda p: str(p)):
        if jp.name.startswith("."):
            continue
        if "unofficial" in jp.name.lower():
            continue
        try:
            preview = json.loads(jp.read_text(encoding="utf-8"))
            if isinstance(preview, dict) and "images" in preview and "annotations" in preview:
                coco_jsons.append(jp)
        except Exception:
            continue

    if coco_jsons:
        # Prefer exact official annotations.json if present so we never double-load splits
        official = [jp for jp in coco_jsons if jp.name == "annotations.json"]
        if official:
            coco_jsons = [official[0]]

        merged_boxes: dict[Path, list[BBox5]] = defaultdict(list)
        for jp in coco_jsons:
            # Index images relative to the JSON's parent dir (handles TACO data/batch_*/000000.jpg)
            rel_map, name_map = _index_images_for_coco(jp.parent)
            fallback_rel_map, fallback_name_map = _index_images_for_coco(source_root)
            boxes_by_name, c_stats = parse_coco_annotations(
                jp, exclude_category_names=exclude_categories
            )
            stats["coco_excluded_boxes"] += c_stats["excluded_category_boxes"]
            stats["coco_invalid_boxes"] += c_stats["invalid_boxes"]
            for fname, boxes in boxes_by_name.items():
                resolved = _resolve_coco_image_path(fname, rel_map, name_map)
                if resolved is None:
                    resolved = _resolve_coco_image_path(
                        fname, fallback_rel_map, fallback_name_map
                    )
                if resolved is not None:
                    merged_boxes[resolved].extend(boxes)

        records: list[V2Record] = []
        for idx, img_path in enumerate(sorted(merged_boxes, key=lambda p: str(p))):
            boxes = merged_boxes[img_path]
            if not boxes:
                stats["empty_labels_skipped"] += 1
                continue
            try:
                rec = _build_record_from_image(
                    img_path=img_path,
                    source=source_name,
                    record_id=f"{id_prefix}_{idx:06d}",
                    boxes=boxes,
                )
                # Disambiguate parent batch dirs (e.g., TACO batch_1/000000.jpg vs batch_10/000000.jpg)
                if source_name == "taco_kaggle":
                    rec.base_stem = f"{_sanitize_stem(img_path.parent.name).lower()}_{rec.base_stem}"
            except Exception:
                stats["corrupt_skipped"] += 1
                continue
            records.append(rec)

        stats["loaded_raw"] = len(records)
        stats["after_rf_dedup"] = len(records)
        stats["after_cap"] = len(records)
        return records, stats

    # Fallback: YOLO layout (split subdirs or recursive)
    has_split_dirs = any((source_root / s / "images").is_dir() for s in ("train", "valid", "test"))
    return _load_yolo_source(
        source_root=source_root,
        source_name=source_name,
        id_prefix=id_prefix,
        skip_empty_labels=True,
        dedup_rf=False,
        cap=None,
        seed=42,
        subdirs=("train", "valid", "test") if has_split_dirs else None,
    )


def _load_plitterstreet(
    raw_dir: Path,
    cap: int,
    seed: int,
) -> tuple[list[V2Record], dict[str, int]]:
    stats: dict[str, int] = {
        "loaded_raw": 0,
        "after_rf_dedup": 0,
        "after_cap": 0,
        "empty_labels_skipped": 0,
        "corrupt_skipped": 0,
        "coco_excluded_boxes": 0,
        "coco_invalid_boxes": 0,
    }
    img_root = raw_dir / "plitterstreet" / "extracted"
    coco_path = (
        raw_dir
        / "plitterstreet"
        / "annotations_extracted"
        / "annotations"
        / "10_class_splits"
        / "annotations_all.json"
    )
    if not img_root.is_dir() or not coco_path.is_file():
        return [], stats

    rel_map, name_map = _index_images_for_coco(img_root)
    if not rel_map:
        return [], stats

    boxes_by_name, c_stats = parse_coco_annotations(
        coco_path, exclude_category_names=PLITTER_EXCLUDE_CATEGORIES
    )
    stats["coco_excluded_boxes"] = c_stats["excluded_category_boxes"]
    stats["coco_invalid_boxes"] = c_stats["invalid_boxes"]

    records: list[V2Record] = []
    for idx, (fname, boxes) in enumerate(sorted(boxes_by_name.items())):
        if not boxes:
            stats["empty_labels_skipped"] += 1
            continue
        img_path = _resolve_coco_image_path(fname, rel_map, name_map)
        if img_path is None:
            continue
        try:
            rec = _build_record_from_image(
                img_path=img_path,
                source="plitterstreet",
                record_id=f"plitter_{idx:06d}",
                boxes=boxes,
                clip_key=extract_plitter_clip_key(img_path.name),
            )
        except Exception:
            stats["corrupt_skipped"] += 1
            continue
        records.append(rec)

    stats["loaded_raw"] = len(records)
    stats["after_rf_dedup"] = len(records)
    sampled = sample_plitter_across_clips(records, cap=cap, seed=seed)
    stats["after_cap"] = len(sampled)
    return sampled, stats


def _load_uci_no_garbage(raw_dir: Path) -> tuple[list[V2Record], dict[str, int]]:
    img_dir = (
        raw_dir
        / "Urban Civic Issues Image Dataset Potholes and Garb"
        / "garbage"
        / "no"
    )
    stats = {"loaded_raw": 0, "corrupt_skipped": 0}
    if not img_dir.is_dir():
        return [], stats

    records: list[V2Record] = []
    for idx, img_path in enumerate(_iter_images_recursive(img_dir)):
        try:
            rec = _build_record_from_image(
                img_path=img_path,
                source="uci_no_garbage",
                record_id=f"uci_{idx:06d}",
                boxes=[],
            )
        except Exception:
            stats["corrupt_skipped"] += 1
            continue
        records.append(rec)

    stats["loaded_raw"] = len(records)
    return records, stats


def _run_batch_autolabel_v2(
    records: list[V2Record],
    model,
    device: str,
    conf_thresh: float,
    batch_size: int,
    max_side: int,
) -> dict[str, int]:
    totals: dict[str, int] = {
        "kept_person": 0,
        "kept_vehicle": 0,
        "dropped_low_conf": 0,
        "dropped_other_class": 0,
        "dropped_nms": 0,
        "dropped_litter_overlap": 0,
    }
    if not records:
        return totals

    for start in range(0, len(records), batch_size):
        batch_recs = records[start : start + batch_size]
        batch_imgs: list[Image.Image] = []
        try:
            for rec in batch_recs:
                rgb = _load_transposed_rgb(Path(rec.image_path))
                resized = resize_max_side(rgb, max_side=max_side)
                if resized is not rgb:
                    rgb.close()
                batch_imgs.append(resized)

            results = model.predict(
                batch_imgs,
                conf=0.25,
                verbose=False,
                device=device,
                imgsz=640,
            )
        finally:
            for im in batch_imgs:
                im.close()

        for rec, res in zip(batch_recs, results):
            coco_dets = _extract_coco_detections(res)
            combined, stats = merge_and_filter_autolabels(
                rec.boxes,
                coco_dets,
                conf_thresh=conf_thresh,
            )
            rec.boxes = combined
            rec.has_litter = any(b[0] == 2 for b in combined)
            rec.has_pv = any(b[0] in (0, 1) for b in combined)
            for k, v in stats.items():
                totals[k] += v

    return totals


def _export_splits_v2(
    splits: dict[str, list[V2Record]],
    out_dir: Path,
    max_side: int,
) -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    for split_name in ("train", "val", "test"):
        (out_dir / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split_name).mkdir(parents=True, exist_ok=True)

    used_names: dict[str, set[str]] = {s: set() for s in ("train", "val", "test")}
    for split_name, recs in splits.items():
        for rec in recs:
            src_path = Path(rec.image_path)
            if rec.source == "taco_kaggle":
                stem = _sanitize_stem(f"{src_path.parent.name}_{src_path.stem}")
            else:
                stem = _sanitize_stem(src_path.stem)
            base_name = f"{rec.source}_{stem}"
            if base_name in used_names[split_name]:
                base_name = f"{base_name}_{rec.sha256[:8]}"
            used_names[split_name].add(base_name)

            out_img = out_dir / "images" / split_name / f"{base_name}.jpg"
            out_lbl = out_dir / "labels" / split_name / f"{base_name}.txt"

            rgb = _load_transposed_rgb(src_path)
            resized = resize_max_side(rgb, max_side=max_side)
            try:
                resized.save(out_img, format="JPEG", quality=95)
            finally:
                if resized is not rgb:
                    resized.close()
                rgb.close()

            out_lbl.write_text(format_yolo_label(rec.boxes), encoding="utf-8")


def _compute_litter_size_buckets(boxes: Iterable[BBox5]) -> dict[str, int]:
    buckets = {
        "small_lt_32sq": 0,
        "medium_32sq_to_96sq": 0,
        "large_ge_96sq": 0,
    }
    for cls_id, _, _, w, h in boxes:
        if cls_id != 2:
            continue
        area_640 = (w * 640.0) * (h * 640.0)
        if area_640 < 32.0 * 32.0:
            buckets["small_lt_32sq"] += 1
        elif area_640 < 96.0 * 96.0:
            buckets["medium_32sq_to_96sq"] += 1
        else:
            buckets["large_ge_96sq"] += 1
    return buckets


def _build_manifest_v2(
    splits: dict[str, list[V2Record]],
    args: argparse.Namespace,
    source_load_stats: dict[str, dict[str, int]],
    dedup_stats: dict[str, int],
    litter_autolabel_stats: dict[str, int],
    uci_autolabel_stats: dict[str, int],
) -> dict[str, object]:
    split_image_counts: dict[str, int] = {}
    split_class_box_counts: dict[str, dict[str, int]] = {}
    split_image_with_class_counts: dict[str, dict[str, int]] = {}
    split_empty_bg_counts: dict[str, int] = {}
    split_litter_size_buckets: dict[str, dict[str, int]] = {}
    final_source_counts: dict[str, int] = defaultdict(int)
    all_groups: set[str] = set()
    total_litter_boxes: list[BBox5] = []

    for split_name in ("train", "val", "test"):
        recs = splits[split_name]
        split_image_counts[split_name] = len(recs)
        box_counts = {name: 0 for name in CLASS_NAMES.values()}
        img_class_counts = {name: 0 for name in CLASS_NAMES.values()}
        empty_bg = 0
        split_boxes: list[BBox5] = []

        for rec in recs:
            all_groups.add(rec.group_id)
            final_source_counts[rec.source] += 1
            if not rec.boxes:
                empty_bg += 1
            seen_classes: set[int] = set()
            for box in rec.boxes:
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

    polygon_conversions_by_source = {
        src: st.get("polygon_converted", 0)
        for src, st in source_load_stats.items()
        if st.get("polygon_converted", 0) > 0
    }
    total_polygon_conversions = sum(
        st.get("polygon_converted", 0) for st in source_load_stats.values()
    )
    combined_autolabel = {
        k: litter_autolabel_stats[k] + uci_autolabel_stats[k]
        for k in litter_autolabel_stats
    }

    return {
        "seed": args.seed,
        "conf_thresh": args.conf,
        "max_side": args.max_side,
        "sources_final_counts": dict(sorted(final_source_counts.items())),
        "source_load_stats": source_load_stats,
        "dedup_stats": dedup_stats,
        "polygon_conversions": {
            "total": total_polygon_conversions,
            "by_source": polygon_conversions_by_source,
        },
        "autolabel_stats": {
            "total": combined_autolabel,
            "litter_sources": litter_autolabel_stats,
            "uci_no_garbage_all_candidates": uci_autolabel_stats,
        },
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
        description="Build leakage-free multi-source Dataset v2 for litter-edge-ml."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("/Volumes/T7/hobbies/litter-edge-ml/data/raw_datasets"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/Volumes/T7/hobbies/litter-edge-ml/data/datasets/v2"),
    )
    parser.add_argument(
        "--yaml-out",
        type=Path,
        default=Path("/Volumes/T7/hobbies/litter-edge-ml/configs/dataset_v2.yaml"),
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
    parser.add_argument("--cap-garbage6", type=int, default=800)
    parser.add_argument("--cap-garbage7", type=int, default=800)
    parser.add_argument("--cap-uci-pv", type=int, default=900)
    parser.add_argument("--cap-uci-bg", type=int, default=250)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    from ultralytics import YOLO

    args = parse_args(argv)
    raw_dir = args.raw_dir.resolve()
    out_dir = args.out_dir.resolve()
    yaml_out = args.yaml_out.resolve()

    source_load_stats: dict[str, dict[str, int]] = {}
    litter_candidates: list[V2Record] = []

    # 1. UAVVaste (Zenodo)
    uav_recs, uav_stats = _load_coco_or_yolo_source(
        raw_dir / "uavvaste_zenodo", "uavvaste_zenodo", "uav"
    )
    source_load_stats["uavvaste_zenodo"] = uav_stats
    litter_candidates.extend(uav_recs)

    # 2. PLitterStreet
    pl_recs, pl_stats = _load_plitterstreet(
        raw_dir, cap=args.cap_plitter, seed=args.seed
    )
    source_load_stats["plitterstreet"] = pl_stats
    litter_candidates.extend(pl_recs)

    # 3. TACO (Kaggle)
    taco_recs, taco_stats = _load_coco_or_yolo_source(
        raw_dir / "taco_kaggle", "taco_kaggle", "taco"
    )
    source_load_stats["taco_kaggle"] = taco_stats
    litter_candidates.extend(taco_recs)

    # 4. Domestic Trash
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
    litter_candidates.extend(dt_recs)

    # 5. Waste Detection YOLO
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
    litter_candidates.extend(wy_recs)

    # 6. Garbage Dataset PlusYaml (7-cls)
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
    litter_candidates.extend(g7_recs)

    # 7. Garbage Detection 6-cls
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
    litter_candidates.extend(g6_recs)

    # 8. UCI No-Garbage: load + auto-label first to separate PV vs clean BG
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

    # Global dedup & cluster BEFORE auto-labeling litter sources
    all_candidates = litter_candidates + sampled_pv + sampled_bg
    surviving_records, dedup_stats = global_dedup_and_cluster(
        all_candidates, max_hamming=5
    )

    litter_to_autolabel = [
        r for r in surviving_records if r.source != "uci_no_garbage"
    ]
    litter_autolabel_stats = _run_batch_autolabel_v2(
        litter_to_autolabel,
        model=model,
        device=args.device,
        conf_thresh=args.conf,
        batch_size=args.batch_infer,
        max_side=args.max_side,
    )

    splits = stratified_group_split_v2(
        surviving_records, ratios=(0.8, 0.1, 0.1), seed=args.seed
    )
    verify_no_leakage_v2(splits)

    _export_splits_v2(splits, out_dir, max_side=args.max_side)

    manifest = _build_manifest_v2(
        splits=splits,
        args=args,
        source_load_stats=source_load_stats,
        dedup_stats=dedup_stats,
        litter_autolabel_stats=litter_autolabel_stats,
        uci_autolabel_stats=uci_autolabel_stats,
    )
    (out_dir / "manifest_v2.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    _write_dataset_yaml(yaml_out, out_dir)

    print(
        f"Dataset v2 built at {out_dir}: "
        f"train={manifest['split_image_counts']['train']}, "
        f"val={manifest['split_image_counts']['val']}, "
        f"test={manifest['split_image_counts']['test']}, "
        f"groups={manifest['group_count']}"
    )


if __name__ == "__main__":  # pragma: no cover
    main()
