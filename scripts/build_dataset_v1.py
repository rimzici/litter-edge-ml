"""Build Dataset v1: merge Domestic Trash (litter) + UCI negative samples with
stock yolo26n.pt person/vehicle auto-labeling, dhash near-duplicate clustering,
and leakage-free stratified group splitting.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import re
import shutil
from typing import Iterable

from PIL import Image, ImageOps

CLASS_NAMES: dict[int, str] = {0: "person", 1: "vehicle", 2: "litter"}
COCO_PERSON_IDS: set[int] = {0}
COCO_VEHICLE_IDS: set[int] = {1, 2, 3, 5, 7}  # bicycle, car, motorcycle, bus, truck

ALLOWED_IMAGE_EXTS: set[str] = {".jpg", ".jpeg", ".png"}
BBox5 = tuple[int, float, float, float, float]
Det6 = tuple[int, float, float, float, float, float]

try:
    _RESAMPLE_BILINEAR = Image.Resampling.BILINEAR
except AttributeError:  # pragma: no cover - Pillow < 9.1 fallback
    _RESAMPLE_BILINEAR = Image.BILINEAR


@dataclass
class Record:
    record_id: str
    source: str
    image_path: str
    sha256: str
    dhash: int
    boxes: list[BBox5]
    group_id: str = ""
    has_litter: bool = False
    has_pv: bool = False


def _is_valid_box_coords(cx: float, cy: float, w: float, h: float) -> bool:
    if not (
        math.isfinite(cx)
        and math.isfinite(cy)
        and math.isfinite(w)
        and math.isfinite(h)
    ):
        return False
    return 0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0


def parse_yolo_label(text: str) -> tuple[list[BBox5], int]:
    """Parse YOLO normalized label text into valid 5-tuples and invalid line count."""
    valid_boxes: list[BBox5] = []
    invalid_line_count = 0

    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        tokens = stripped.split()
        if len(tokens) != 5:
            invalid_line_count += 1
            continue

        cls_tok = tokens[0]
        if not (cls_tok.isascii() and cls_tok.isdigit()):
            invalid_line_count += 1
            continue

        try:
            cls_id = int(cls_tok)
            cx = float(tokens[1])
            cy = float(tokens[2])
            w = float(tokens[3])
            h = float(tokens[4])
        except ValueError:
            invalid_line_count += 1
            continue

        if cls_id < 0 or not _is_valid_box_coords(cx, cy, w, h):
            invalid_line_count += 1
            continue

        valid_boxes.append((cls_id, cx, cy, w, h))

    return valid_boxes, invalid_line_count


def remap_litter_boxes(boxes: list[BBox5]) -> list[BBox5]:
    """Map every box's class_id to 2 (litter), preserving coordinates."""
    return [(2, cx, cy, w, h) for _, cx, cy, w, h in boxes]


def compute_iou_xywh(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    """Compute exact IoU for two normalized center-(cx, cy, w, h) boxes."""
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    if aw <= 0.0 or ah <= 0.0 or bw <= 0.0 or bh <= 0.0:
        return 0.0

    ax1, ay1, ax2, ay2 = ax - aw / 2.0, ay - ah / 2.0, ax + aw / 2.0, ay + ah / 2.0
    bx1, by1, bx2, by2 = bx - bw / 2.0, by - bh / 2.0, bx + bw / 2.0, by + bh / 2.0

    inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = inter_w * inter_h
    if inter <= 0.0:
        return 0.0

    union = aw * ah + bw * bh - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def greedy_nms(detections: list[Det6], iou_thresh: float) -> list[Det6]:
    """Per-class greedy NMS on (cls_id, cx, cy, w, h, conf) detections."""
    by_class: dict[int, list[Det6]] = defaultdict(list)
    for det in detections:
        by_class[det[0]].append(det)

    kept_all: list[Det6] = []
    for cls_id in sorted(by_class):
        ordered = sorted(by_class[cls_id], key=lambda d: d[5], reverse=True)
        kept_cls: list[Det6] = []
        for candidate in ordered:
            c_box = (candidate[1], candidate[2], candidate[3], candidate[4])
            if all(
                compute_iou_xywh(c_box, (k[1], k[2], k[3], k[4])) < iou_thresh
                for k in kept_cls
            ):
                kept_cls.append(candidate)
        kept_all.extend(kept_cls)
    return kept_all


def merge_and_filter_autolabels(
    litter_boxes: list[BBox5],
    coco_detections: list[Det6],
    conf_thresh: float = 0.40,
    litter_iou_thresh: float = 0.50,
    vehicle_nms_iou: float = 0.65,
) -> tuple[list[BBox5], dict[str, int]]:
    """Filter COCO detections, run per-class NMS, suppress litter overlaps, and merge."""
    stats: dict[str, int] = {
        "kept_person": 0,
        "kept_vehicle": 0,
        "dropped_low_conf": 0,
        "dropped_other_class": 0,
        "dropped_nms": 0,
        "dropped_litter_overlap": 0,
    }

    mapped: list[Det6] = []
    for coco_cls, cx, cy, w, h, conf in coco_detections:
        if not math.isfinite(conf) or conf < conf_thresh:
            stats["dropped_low_conf"] += 1
            continue
        if coco_cls in COCO_PERSON_IDS:
            unified_cls = 0
        elif coco_cls in COCO_VEHICLE_IDS:
            unified_cls = 1
        else:
            stats["dropped_other_class"] += 1
            continue

        if not _is_valid_box_coords(cx, cy, w, h):
            continue
        mapped.append((unified_cls, cx, cy, w, h, conf))

    nms_kept = greedy_nms(mapped, vehicle_nms_iou)
    stats["dropped_nms"] = len(mapped) - len(nms_kept)

    litter_coords = [(cx, cy, w, h) for _, cx, cy, w, h in litter_boxes]
    kept_autolabels: list[BBox5] = []
    for cls_id, cx, cy, w, h, _ in nms_kept:
        det_coords = (cx, cy, w, h)
        if any(
            compute_iou_xywh(det_coords, l_box) >= litter_iou_thresh
            for l_box in litter_coords
        ):
            stats["dropped_litter_overlap"] += 1
            continue
        kept_autolabels.append((cls_id, cx, cy, w, h))
        if cls_id == 0:
            stats["kept_person"] += 1
        elif cls_id == 1:
            stats["kept_vehicle"] += 1

    combined = list(litter_boxes) + kept_autolabels
    return combined, stats


def compute_dhash(pil_img: Image.Image, hash_size: int = 8) -> int:
    """Compute row-major difference hash (dhash) as an unsigned integer."""
    gray = pil_img.convert("L").resize(
        (hash_size + 1, hash_size), resample=_RESAMPLE_BILINEAR
    )
    pixels = gray.load()
    result = 0
    for y in range(hash_size):
        for x in range(hash_size):
            result = (result << 1) | (1 if pixels[x + 1, y] > pixels[x, y] else 0)
    return result


def hamming_distance(a: int, b: int) -> int:
    """Compute Hamming distance between two integer hashes."""
    return (a ^ b).bit_count()


def cluster_near_duplicates(
    records: list[Record], max_hamming: int = 5
) -> dict[str, str]:
    """Union-Find near-duplicate clustering within each source."""
    by_source: dict[str, list[Record]] = defaultdict(list)
    for rec in records:
        by_source[rec.source].append(rec)

    assignments: dict[str, str] = {}

    for source in sorted(by_source):
        src_recs = sorted(by_source[source], key=lambda r: r.record_id)
        n = len(src_recs)
        parent = list(range(n))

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

        for i in range(n):
            ri = src_recs[i]
            for j in range(i + 1, n):
                rj = src_recs[j]
                if (
                    ri.sha256 == rj.sha256
                    or hamming_distance(ri.dhash, rj.dhash) <= max_hamming
                ):
                    union(i, j)

        components: dict[int, list[Record]] = defaultdict(list)
        for i, rec in enumerate(src_recs):
            components[find(i)].append(rec)

        for comp_recs in components.values():
            min_rec_id = min(r.record_id for r in comp_recs)
            group_id = f"{source}_g{min_rec_id}"
            for rec in comp_recs:
                rec.group_id = group_id
                assignments[rec.record_id] = group_id

    return assignments


def _allocate_stratum_counts(
    n: int, ratios: tuple[float, float, float]
) -> tuple[int, int, int]:
    """Compute (n_train, n_val, n_test) for a stratum of size n."""
    if n <= 0:
        return 0, 0, 0
    total_r = sum(ratios)
    if total_r <= 0:
        raise ValueError("Split ratios must sum to a positive value.")
    rv = ratios[1] / total_r
    re_ = ratios[2] / total_r

    if n >= 3:
        n_val = max(1, round(n * rv)) if rv > 0 else 0
        n_test = max(1, round(n * re_)) if re_ > 0 else 0
        if n_val + n_test >= n:
            n_val = 1 if rv > 0 else 0
            n_test = 1 if re_ > 0 else 0
            while n_val + n_test >= n:
                if n_val >= n_test and n_val > 0:
                    n_val -= 1
                elif n_test > 0:
                    n_test -= 1
                else:
                    break
        n_train = n - n_val - n_test
        return n_train, n_val, n_test

    n_val = round(n * rv)
    n_test = round(n * re_)
    if n_val + n_test > n:
        if n_test > 0:
            n_test = max(0, n - n_val)
        if n_val + n_test > n:
            n_val = n - n_test
    n_train = n - n_val - n_test
    return n_train, n_val, n_test


def stratified_group_split(
    records: list[Record],
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 42,
) -> dict[str, list[Record]]:
    """Split records by group_id, stratified by (source, has_litter, has_pv)."""
    groups: dict[str, list[Record]] = defaultdict(list)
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
    splits: dict[str, list[Record]] = {"train": [], "val": [], "test": []}

    for stratum_key in sorted(strata):
        gids = sorted(strata[stratum_key])
        rng.shuffle(gids)
        n_train, n_val, n_test = _allocate_stratum_counts(len(gids), ratios)

        train_gids = gids[:n_train]
        val_gids = gids[n_train : n_train + n_val]
        test_gids = gids[n_train + n_val : n_train + n_val + n_test]

        for gid in train_gids:
            splits["train"].extend(groups[gid])
        for gid in val_gids:
            splits["val"].extend(groups[gid])
        for gid in test_gids:
            splits["test"].extend(groups[gid])

    return splits


def verify_no_leakage(splits: dict[str, list[Record]]) -> None:
    """Assert zero sha256 overlap, zero group_id overlap, and all boxes valid."""
    sha_to_split: dict[str, str] = {}
    group_to_split: dict[str, str] = {}

    for split_name, recs in splits.items():
        for rec in recs:
            prev_sha_split = sha_to_split.get(rec.sha256)
            if prev_sha_split is not None and prev_sha_split != split_name:
                raise AssertionError(
                    f"SHA256 leakage detected: {rec.sha256} in {prev_sha_split} and {split_name}"
                )
            sha_to_split[rec.sha256] = split_name

            if not rec.group_id:
                raise AssertionError(
                    f"Record {rec.record_id} in {split_name} has empty group_id"
                )
            prev_grp_split = group_to_split.get(rec.group_id)
            if prev_grp_split is not None and prev_grp_split != split_name:
                raise AssertionError(
                    f"Group leakage detected: {rec.group_id} in {prev_grp_split} and {split_name}"
                )
            group_to_split[rec.group_id] = split_name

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


def format_yolo_label(boxes: list[BBox5]) -> str:
    """Format 5-tuple boxes into YOLO label text."""
    if not boxes:
        return ""
    lines = [
        f"{int(cls_id)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"
        for cls_id, cx, cy, w, h in boxes
    ]
    return "\n".join(lines) + "\n"


def _compute_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_transposed_rgb(path: Path) -> Image.Image:
    with Image.open(path) as img:
        img.load()
        transposed = ImageOps.exif_transpose(img)
        return transposed.convert("RGB")


def _extract_coco_detections(result) -> list[Det6]:
    dets: list[Det6] = []
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return dets
    cls_list = boxes.cls.tolist()
    xywhn_list = boxes.xywhn.tolist()
    conf_list = boxes.conf.tolist()
    for cls_val, (cx, cy, w, h), conf_val in zip(cls_list, xywhn_list, conf_list):
        dets.append(
            (int(cls_val), float(cx), float(cy), float(w), float(h), float(conf_val))
        )
    return dets


def _run_batch_autolabel(
    records: list[Record],
    model,
    device: str,
    conf_thresh: float,
    batch_size: int,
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
        batch_imgs = [_load_transposed_rgb(Path(r.image_path)) for r in batch_recs]
        try:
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


def _balanced_sample_uci_pv(
    pv_candidates: list[Record],
    max_samples: int,
    rng: random.Random,
) -> list[Record]:
    """Sample up to max_samples balancing person-only, vehicle-only, and both."""
    if max_samples <= 0 or not pv_candidates:
        return []
    if len(pv_candidates) <= max_samples:
        return list(pv_candidates)

    only_person: list[Record] = []
    only_vehicle: list[Record] = []
    both: list[Record] = []

    for rec in sorted(pv_candidates, key=lambda r: r.record_id):
        classes = {b[0] for b in rec.boxes}
        has_p = 0 in classes
        has_v = 1 in classes
        if has_p and has_v:
            both.append(rec)
        elif has_p:
            only_person.append(rec)
        elif has_v:
            only_vehicle.append(rec)

    buckets = [only_person, only_vehicle, both]
    for bucket in buckets:
        rng.shuffle(bucket)

    selected: list[Record] = []
    indices = [0, 0, 0]
    while len(selected) < max_samples:
        progressed = False
        for b_idx, bucket in enumerate(buckets):
            if len(selected) >= max_samples:
                break
            if indices[b_idx] < len(bucket):
                selected.append(bucket[indices[b_idx]])
                indices[b_idx] += 1
                progressed = True
        if not progressed:
            break

    return selected


def _sanitize_stem(stem: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")
    return cleaned or "img"


def _iter_sorted_files(directory: Path) -> Iterable[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        (p for p in directory.iterdir() if p.is_file() and not p.name.startswith(".")),
        key=lambda p: p.name,
    )


def _load_domestic_trash(
    raw_dir: Path,
    seen_sha256: set[str],
) -> tuple[list[Record], dict[str, int]]:
    base = raw_dir / "Domestic Trash.v1i.yolo26"
    records: list[Record] = []
    counts = {
        "corrupt_skipped": 0,
        "exact_dups_skipped": 0,
        "invalid_label_lines": 0,
    }
    idx = 0

    for sub in ("train", "valid", "test"):
        img_dir = base / sub / "images"
        lbl_dir = base / sub / "labels"
        for img_path in _iter_sorted_files(img_dir):
            if img_path.suffix.lower() not in ALLOWED_IMAGE_EXTS:
                continue
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.is_file():
                counts["corrupt_skipped"] += 1
                continue
            try:
                sha = _compute_sha256(img_path)
                if sha in seen_sha256:
                    counts["exact_dups_skipped"] += 1
                    continue
                rgb = _load_transposed_rgb(img_path)
                try:
                    dhash_val = compute_dhash(rgb)
                finally:
                    rgb.close()
                lbl_text = lbl_path.read_text(encoding="utf-8", errors="replace")
            except Exception:
                counts["corrupt_skipped"] += 1
                continue

            seen_sha256.add(sha)
            parsed_boxes, invalid_lines = parse_yolo_label(lbl_text)
            counts["invalid_label_lines"] += invalid_lines
            litter_boxes = remap_litter_boxes(parsed_boxes)

            rec = Record(
                record_id=f"dt_{sub}_{idx:05d}",
                source="domestic_trash",
                image_path=str(img_path),
                sha256=sha,
                dhash=dhash_val,
                boxes=litter_boxes,
                has_litter=len(litter_boxes) > 0,
                has_pv=False,
            )
            records.append(rec)
            idx += 1

    return records, counts


def _load_uci_no_garbage(
    raw_dir: Path,
    seen_sha256: set[str],
) -> tuple[list[Record], dict[str, int]]:
    img_dir = (
        raw_dir
        / "Urban Civic Issues Image Dataset Potholes and Garb"
        / "garbage"
        / "no"
    )
    records: list[Record] = []
    counts = {"corrupt_skipped": 0, "exact_dups_skipped": 0}
    idx = 0

    for img_path in _iter_sorted_files(img_dir):
        if img_path.suffix.lower() not in ALLOWED_IMAGE_EXTS:
            continue
        try:
            sha = _compute_sha256(img_path)
            if sha in seen_sha256:
                counts["exact_dups_skipped"] += 1
                continue
            rgb = _load_transposed_rgb(img_path)
            try:
                dhash_val = compute_dhash(rgb)
            finally:
                rgb.close()
        except Exception:
            counts["corrupt_skipped"] += 1
            continue

        seen_sha256.add(sha)
        records.append(
            Record(
                record_id=f"uci_{idx:05d}",
                source="uci_no_garbage",
                image_path=str(img_path),
                sha256=sha,
                dhash=dhash_val,
                boxes=[],
                has_litter=False,
                has_pv=False,
            )
        )
        idx += 1

    return records, counts


def _write_dataset_yaml(yaml_out: Path, out_dir: Path) -> None:
    yaml_out.parent.mkdir(parents=True, exist_ok=True)
    content = (
        f"path: {out_dir}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "nc: 3\n"
        "names:\n"
        "  0: person\n"
        "  1: vehicle\n"
        "  2: litter\n"
    )
    yaml_out.write_text(content, encoding="utf-8")


def _export_splits(splits: dict[str, list[Record]], out_dir: Path) -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    for split_name in ("train", "val", "test"):
        (out_dir / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split_name).mkdir(parents=True, exist_ok=True)

    used_names: dict[str, set[str]] = {s: set() for s in ("train", "val", "test")}
    for split_name, recs in splits.items():
        for rec in recs:
            src_path = Path(rec.image_path)
            stem = _sanitize_stem(src_path.stem)
            base_name = f"{rec.source}_{stem}"
            if base_name in used_names[split_name]:
                base_name = f"{base_name}_{rec.sha256[:8]}"
            used_names[split_name].add(base_name)

            out_img = out_dir / "images" / split_name / f"{base_name}.jpg"
            out_lbl = out_dir / "labels" / split_name / f"{base_name}.txt"

            rgb = _load_transposed_rgb(src_path)
            try:
                rgb.save(out_img, format="JPEG", quality=95)
            finally:
                rgb.close()

            out_lbl.write_text(format_yolo_label(rec.boxes), encoding="utf-8")


def _build_manifest(
    splits: dict[str, list[Record]],
    seed: int,
    conf_thresh: float,
    dt_count: int,
    uci_sampled_pv_count: int,
    uci_sampled_bg_count: int,
    dt_autolabel_stats: dict[str, int],
    uci_autolabel_stats: dict[str, int],
    corrupt_skipped: int,
    exact_dups_skipped: int,
    invalid_label_lines: int,
) -> dict[str, object]:
    split_image_counts: dict[str, int] = {}
    split_class_box_counts: dict[str, dict[str, int]] = {}
    split_image_with_class_counts: dict[str, dict[str, int]] = {}
    split_empty_bg_counts: dict[str, int] = {}
    all_groups: set[str] = set()

    for split_name in ("train", "val", "test"):
        recs = splits[split_name]
        split_image_counts[split_name] = len(recs)
        box_counts = {name: 0 for name in CLASS_NAMES.values()}
        img_class_counts = {name: 0 for name in CLASS_NAMES.values()}
        empty_bg = 0

        for rec in recs:
            all_groups.add(rec.group_id)
            if not rec.boxes:
                empty_bg += 1
            seen_classes: set[int] = set()
            for cls_id, *_ in rec.boxes:
                cls_name = CLASS_NAMES[cls_id]
                box_counts[cls_name] += 1
                seen_classes.add(cls_id)
            for cls_id in seen_classes:
                img_class_counts[CLASS_NAMES[cls_id]] += 1

        split_class_box_counts[split_name] = box_counts
        split_image_with_class_counts[split_name] = img_class_counts
        split_empty_bg_counts[split_name] = empty_bg

    combined_autolabel_stats = {
        k: dt_autolabel_stats[k] + uci_autolabel_stats[k] for k in dt_autolabel_stats
    }

    return {
        "seed": seed,
        "conf_thresh": conf_thresh,
        "sources": {
            "domestic_trash": dt_count,
            "uci_no_garbage_pv": uci_sampled_pv_count,
            "uci_no_garbage_bg": uci_sampled_bg_count,
        },
        "autolabel_stats": {
            "total": combined_autolabel_stats,
            "domestic_trash": dt_autolabel_stats,
            "uci_no_garbage_all_candidates": uci_autolabel_stats,
        },
        "split_image_counts": split_image_counts,
        "split_class_box_counts": split_class_box_counts,
        "split_image_with_class_counts": split_image_with_class_counts,
        "split_empty_bg_counts": split_empty_bg_counts,
        "group_count": len(all_groups),
        "leakage_check": "PASSED",
        "corrupt_skipped": corrupt_skipped,
        "exact_dups_skipped": exact_dups_skipped,
        "invalid_label_lines": invalid_label_lines,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build leakage-free Dataset v1 for litter-edge-ml."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("/Volumes/T7/hobbies/litter-edge-ml/data/raw_datasets"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/Volumes/T7/hobbies/litter-edge-ml/data/datasets/v1"),
    )
    parser.add_argument(
        "--yaml-out",
        type=Path,
        default=Path("/Volumes/T7/hobbies/litter-edge-ml/configs/dataset_v1.yaml"),
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("/Volumes/T7/hobbies/litter-edge-ml/models/yolo26n.pt"),
    )
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--conf", type=float, default=0.40)
    parser.add_argument("--max-uci-pv", type=int, default=250)
    parser.add_argument("--max-uci-bg", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-infer", type=int, default=16)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    from ultralytics import YOLO

    args = parse_args(argv)
    raw_dir = args.raw_dir.resolve()
    out_dir = args.out_dir.resolve()
    yaml_out = args.yaml_out.resolve()

    seen_sha256: set[str] = set()

    # Step 1: Load Source A (Domestic Trash)
    dt_records, dt_counts = _load_domestic_trash(raw_dir, seen_sha256)

    # Step 2: Auto-label Domestic Trash with stock yolo26n.pt
    model = YOLO(str(args.model))
    dt_autolabel_stats = _run_batch_autolabel(
        dt_records,
        model=model,
        device=args.device,
        conf_thresh=args.conf,
        batch_size=args.batch_infer,
    )

    # Step 3: Load Source B (UCI garbage/no) & auto-label + balanced sample
    uci_records, uci_counts = _load_uci_no_garbage(raw_dir, seen_sha256)
    uci_autolabel_stats = _run_batch_autolabel(
        uci_records,
        model=model,
        device=args.device,
        conf_thresh=args.conf,
        batch_size=args.batch_infer,
    )

    pv_candidates = [r for r in uci_records if len(r.boxes) > 0]
    bg_candidates = [r for r in uci_records if len(r.boxes) == 0]

    rng = random.Random(args.seed)
    sampled_pv = _balanced_sample_uci_pv(pv_candidates, args.max_uci_pv, rng)
    bg_pool = sorted(bg_candidates, key=lambda r: r.record_id)
    rng.shuffle(bg_pool)
    sampled_bg = bg_pool[: max(0, args.max_uci_bg)]

    # Step 4: Combine, cluster near-duplicates, stratified group split, verify
    all_records = dt_records + sampled_pv + sampled_bg
    cluster_near_duplicates(all_records, max_hamming=5)
    splits = stratified_group_split(all_records, (0.8, 0.1, 0.1), seed=args.seed)
    verify_no_leakage(splits)

    # Step 5: Export JPEG + YOLO labels
    _export_splits(splits, out_dir)

    # Step 6: Write manifest_v1.json
    manifest = _build_manifest(
        splits=splits,
        seed=args.seed,
        conf_thresh=args.conf,
        dt_count=len(dt_records),
        uci_sampled_pv_count=len(sampled_pv),
        uci_sampled_bg_count=len(sampled_bg),
        dt_autolabel_stats=dt_autolabel_stats,
        uci_autolabel_stats=uci_autolabel_stats,
        corrupt_skipped=dt_counts["corrupt_skipped"] + uci_counts["corrupt_skipped"],
        exact_dups_skipped=(
            dt_counts["exact_dups_skipped"] + uci_counts["exact_dups_skipped"]
        ),
        invalid_label_lines=dt_counts["invalid_label_lines"],
    )
    (out_dir / "manifest_v1.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    # Step 7: Write dataset_v1.yaml
    _write_dataset_yaml(yaml_out, out_dir)

    print(
        f"Dataset v1 built at {out_dir}: "
        f"train={manifest['split_image_counts']['train']}, "
        f"val={manifest['split_image_counts']['val']}, "
        f"test={manifest['split_image_counts']['test']}, "
        f"groups={manifest['group_count']}"
    )


if __name__ == "__main__":  # pragma: no cover
    main()
