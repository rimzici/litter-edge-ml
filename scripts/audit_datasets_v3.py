"""Dataset audit v3 CLI for candidate raw datasets in `data/raw_datasets`.

Scans the five v3 target raw datasets (`uavvaste_hf`, `visdrone_det`,
`exdark_hf`, `coco_val2017`, and `plitterstreet`), gracefully marking
missing/empty directories as `"MISSING"`, and emits a structured JSON report
plus Markdown summary.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from typing import Any
import zipfile

from PIL import Image

DEFAULT_RAW_DIR = Path("/Volumes/T7/hobbies/litter-edge-ml/data/raw_datasets")
DEFAULT_JSON_OUT = Path("/Volumes/T7/hobbies/litter-edge-ml/docs/dataset_audit_v3.json")

DATASET_NAMES: tuple[str, ...] = (
    "uavvaste_hf",
    "visdrone_det",
    "exdark_hf",
    "coco_val2017",
    "plitterstreet",
)

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
)
IGNORED_TXT_FILENAMES: frozenset[str] = frozenset(
    {"classes.txt", "readme.txt", "notes.txt", "requirements.txt", "license.txt"}
)

DEFAULT_HEALTH_SAMPLE_LIMIT = 500
DEFAULT_COCO_SIZE_SAMPLE_LIMIT = 200
EXIF_ORIENTATION_TAG = 274
EXIF_TRANSPOSE_ORIENTATIONS: frozenset[int] = frozenset({5, 6, 7, 8})
VISDRONE_CATEGORY_NAMES: dict[int, str] = {
    0: "ignored_regions",
    1: "pedestrian",
    2: "people",
    3: "bicycle",
    4: "car",
    5: "van",
    6: "truck",
    7: "tricycle",
    8: "awning-tricycle",
    9: "bus",
    10: "motor",
    11: "others",
}
PLITTERSTREET_TARGET_REL = "annotations/10_class_splits/annotations_all.json"


def is_ignored_name(name: str) -> bool:
    """Return True for dotfiles and macOS `__MACOSX` entries."""
    return name.startswith(".") or name == "__MACOSX"


def walk_visible(root: Path):
    """Yield `(dirpath, dirnames, filenames)` skipping dotfiles and `__MACOSX`."""
    for current, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not is_ignored_name(d))
        visible_files = sorted(f for f in filenames if not is_ignored_name(f))
        yield Path(current), dirnames, visible_files


def has_visible_content(root: Path) -> bool:
    """Return True if `root` exists and contains at least one visible entry."""
    if not root.is_dir():
        return False
    for _, dirnames, filenames in walk_visible(root):
        if dirnames or filenames:
            return True
    return False


def build_tree_summary(root: Path, max_depth: int = 3) -> list[dict[str, Any]]:
    """Summarize directory structure up to `max_depth`, skipping hidden entries."""
    entries: list[dict[str, Any]] = []
    for current, dirnames, filenames in walk_visible(root):
        rel = current.relative_to(root)
        depth = 0 if rel == Path(".") else len(rel.parts)
        if depth >= max_depth:
            dirnames[:] = []

        ext_counts: Counter[str] = Counter()
        for fname in filenames:
            ext = Path(fname).suffix.lower() or "<no_ext>"
            ext_counts[ext] += 1

        entries.append(
            {
                "path": "." if rel == Path(".") else rel.as_posix(),
                "depth": depth,
                "subdirs": list(dirnames),
                "direct_file_count": len(filenames),
                "direct_extensions": dict(sorted(ext_counts.items())),
            }
        )
    return entries


def sample_evenly(items: list[Any], limit: int) -> list[Any]:
    """Deterministically sample up to `limit` items evenly across `items`."""
    total = len(items)
    if limit <= 0 or total <= limit:
        return list(items)
    indices = [int(i * total / limit) for i in range(limit)]
    return [items[idx] for idx in indices]


def resolution_bucket(width: int, height: int) -> str:
    """Bucket image dimensions by longest side."""
    max_dim = max(width, height)
    if max_dim < 320:
        return "<320"
    if max_dim < 640:
        return "320-639"
    if max_dim < 1024:
        return "640-1023"
    if max_dim < 1920:
        return "1024-1919"
    return ">=1920"


def _read_image_metadata_and_verify(
    img_path: Path,
) -> tuple[int, int, int]:
    """Open image, extract `(width, height, exif_orientation)`, and verify."""
    with Image.open(img_path) as img:
        w, h = img.size
        try:
            exif = img.getexif()
            orientation = int(exif.get(EXIF_ORIENTATION_TAG, 1)) if exif else 1
        except Exception:  # noqa: BLE001
            orientation = 1
        img.verify()
    return w, h, orientation


def check_image_health(
    image_paths: list[Path],
    root: Path,
    verify_all: bool,
    sample_limit: int = DEFAULT_HEALTH_SAMPLE_LIMIT,
) -> dict[str, Any]:
    """Check resolution buckets, `PIL.Image.verify()`, and EXIF orientation."""
    mode = "all" if verify_all else f"sampled(<= {sample_limit})"
    if not image_paths:
        return {
            "mode": mode,
            "total_images": 0,
            "checked_images": 0,
            "valid_images": 0,
            "corrupt_images": 0,
            "corrupt_samples": [],
            "exif_oriented_count": 0,
            "exif_orientation_counts": {},
            "exif_oriented_samples": [],
            "resolution_buckets": {},
            "top_resolutions": [],
            "width_range": None,
            "height_range": None,
        }

    targets: list[Path] = (
        list(image_paths)
        if verify_all
        else sample_evenly(image_paths, sample_limit)
    )

    bucket_counts: Counter[str] = Counter()
    exact_res_counts: Counter[str] = Counter()
    orientation_counts: Counter[int] = Counter()
    corrupt_samples: list[dict[str, str]] = []
    exif_oriented_samples: list[dict[str, Any]] = []
    valid_count = 0
    corrupt_count = 0
    exif_oriented_count = 0
    widths: list[int] = []
    heights: list[int] = []

    for img_path in targets:
        rel = img_path.relative_to(root).as_posix()
        try:
            w, h, orientation = _read_image_metadata_and_verify(img_path)
            valid_count += 1
            widths.append(w)
            heights.append(h)
            bucket_counts[resolution_bucket(w, h)] += 1
            exact_res_counts[f"{w}x{h}"] += 1
            orientation_counts[orientation] += 1
            if orientation != 1:
                exif_oriented_count += 1
                if len(exif_oriented_samples) < 10:
                    exif_oriented_samples.append(
                        {"file": rel, "orientation": orientation}
                    )
        except Exception as exc:  # noqa: BLE001
            corrupt_count += 1
            if len(corrupt_samples) < 50:
                corrupt_samples.append(
                    {"file": rel, "error": f"{type(exc).__name__}: {exc}"}
                )

    ordered_buckets = ("<320", "320-639", "640-1023", "1024-1919", ">=1920")
    bucket_dict = {
        b: bucket_counts[b] for b in ordered_buckets if bucket_counts[b] > 0
    }

    return {
        "mode": mode,
        "total_images": len(image_paths),
        "checked_images": len(targets),
        "valid_images": valid_count,
        "corrupt_images": corrupt_count,
        "corrupt_samples": corrupt_samples,
        "exif_oriented_count": exif_oriented_count,
        "exif_orientation_counts": {
            str(k): orientation_counts[k] for k in sorted(orientation_counts)
        },
        "exif_oriented_samples": exif_oriented_samples,
        "resolution_buckets": bucket_dict,
        "top_resolutions": [
            {"resolution": res, "count": cnt}
            for res, cnt in exact_res_counts.most_common(10)
        ],
        "width_range": [min(widths), max(widths)] if widths else None,
        "height_range": [min(heights), max(heights)] if heights else None,
    }


def _normalize_rel_str(raw: str) -> str:
    """Normalize a relative path string for matching."""
    cleaned = raw.strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned.lstrip("/")


def _build_image_lookup(
    ds_dir: Path, image_files: list[Path]
) -> tuple[dict[str, Path], dict[str, list[Path]]]:
    """Build relative-path and basename lookup tables for `ds_dir` images."""
    rel_map: dict[str, Path] = {}
    base_map: dict[str, list[Path]] = defaultdict(list)
    for img_path in image_files:
        rel = img_path.relative_to(ds_dir).as_posix()
        rel_map[rel] = img_path
        base_map[img_path.name].append(img_path)
    return rel_map, base_map


def _resolve_coco_image_path(
    img_entry: dict[str, Any],
    json_path: Path | None,
    ds_dir: Path,
    rel_map: dict[str, Path],
    base_map: dict[str, list[Path]],
) -> Path | None:
    """Resolve a COCO `images[]` entry to an image file on disk if present."""
    raw_candidates = [
        _normalize_rel_str(str(img_entry.get("file_name") or "")),
        _normalize_rel_str(str(img_entry.get("path") or "")),
    ]
    candidates = [c for c in raw_candidates if c]
    if not candidates:
        return None

    search_roots: list[Path] = []
    if json_path is not None:
        search_roots.extend(
            [
                json_path.parent,
                json_path.parent.parent,
                json_path.parent.parent / "images",
                json_path.parent / "images",
            ]
        )
    search_roots.extend(
        [
            ds_dir,
            ds_dir / "images",
            ds_dir / "extracted",
            ds_dir / "val2017",
            ds_dir / "train2017",
        ]
    )

    for cand in candidates:
        if cand in rel_map:
            return rel_map[cand]
        for root in search_roots:
            probe = root / cand
            if probe.is_file():
                return probe

    for cand in candidates:
        base = Path(cand).name
        matches = base_map.get(base, [])
        if len(matches) == 1:
            return matches[0]
        if matches:
            return matches[0]

    return None


def _check_coco_raw_vs_exif_sizes(
    coco_images: list[Any],
    json_path: Path | None,
    ds_dir: Path,
    rel_map: dict[str, Path],
    base_map: dict[str, list[Path]],
    sample_limit: int = DEFAULT_COCO_SIZE_SAMPLE_LIMIT,
) -> dict[str, Any]:
    """Compare raw PIL size vs EXIF-oriented size on <= `sample_limit` COCO images."""
    dict_entries = [item for item in coco_images if isinstance(item, dict)]
    sampled = sample_evenly(dict_entries, sample_limit)

    found_on_disk = 0
    missing_on_disk = 0
    error_count = 0
    exif_oriented_count = 0
    raw_vs_exif_mismatch_count = 0
    json_vs_raw_mismatch_count = 0
    json_vs_exif_mismatch_count = 0
    mismatch_samples: list[dict[str, Any]] = []

    for entry in sampled:
        disk_path = _resolve_coco_image_path(
            entry, json_path, ds_dir, rel_map, base_map
        )
        if disk_path is None:
            missing_on_disk += 1
            continue

        found_on_disk += 1
        try:
            with Image.open(disk_path) as img:
                raw_w, raw_h = img.size
                try:
                    exif = img.getexif()
                    orientation = (
                        int(exif.get(EXIF_ORIENTATION_TAG, 1)) if exif else 1
                    )
                except Exception:  # noqa: BLE001
                    orientation = 1
        except Exception:  # noqa: BLE001
            error_count += 1
            continue

        if orientation != 1:
            exif_oriented_count += 1

        exif_w, exif_h = (
            (raw_h, raw_w)
            if orientation in EXIF_TRANSPOSE_ORIENTATIONS
            else (raw_w, raw_h)
        )
        raw_vs_exif_diff = (raw_w, raw_h) != (exif_w, exif_h)
        if raw_vs_exif_diff:
            raw_vs_exif_mismatch_count += 1

        json_w = entry.get("width")
        json_h = entry.get("height")
        has_json_dims = isinstance(json_w, int) and isinstance(json_h, int)
        json_vs_raw_diff = has_json_dims and (json_w, json_h) != (raw_w, raw_h)
        json_vs_exif_diff = has_json_dims and (json_w, json_h) != (exif_w, exif_h)
        if json_vs_raw_diff:
            json_vs_raw_mismatch_count += 1
        if json_vs_exif_diff:
            json_vs_exif_mismatch_count += 1

        if (raw_vs_exif_diff or json_vs_raw_diff or json_vs_exif_diff) and len(
            mismatch_samples
        ) < 10:
            mismatch_samples.append(
                {
                    "file": disk_path.relative_to(ds_dir).as_posix(),
                    "orientation": orientation,
                    "raw_size": [raw_w, raw_h],
                    "exif_size": [exif_w, exif_h],
                    "json_size": [json_w, json_h] if has_json_dims else None,
                }
            )

    return {
        "sample_limit": sample_limit,
        "sampled_entries": len(sampled),
        "found_on_disk": found_on_disk,
        "missing_on_disk": missing_on_disk,
        "error_count": error_count,
        "exif_oriented_count": exif_oriented_count,
        "raw_vs_exif_size_mismatch_count": raw_vs_exif_mismatch_count,
        "json_vs_raw_size_mismatch_count": json_vs_raw_mismatch_count,
        "json_vs_exif_size_mismatch_count": json_vs_exif_mismatch_count,
        "mismatch_samples": mismatch_samples,
    }


def _sanitize_sample_annotation(ann: dict[str, Any]) -> dict[str, Any]:
    """Return a readable copy of a sample COCO annotation."""
    out = dict(ann)
    seg = out.get("segmentation")
    if isinstance(seg, list) and seg and isinstance(seg[0], list) and len(seg[0]) > 20:
        out["segmentation"] = [
            seg[0][:10] + [f"... ({len(seg[0])} coords total)"]
        ]
    elif isinstance(seg, dict) and isinstance(seg.get("counts"), list) and len(seg["counts"]) > 20:
        out["segmentation"] = {
            "size": seg.get("size"),
            "counts_preview": seg["counts"][:10],
            "counts_len": len(seg["counts"]),
        }
    return out


def summarize_coco_payload(
    payload: Any,
    *,
    json_path: Path | None,
    ds_dir: Path,
    rel_map: dict[str, Path],
    base_map: dict[str, list[Path]],
    size_sample_limit: int = DEFAULT_COCO_SIZE_SAMPLE_LIMIT,
) -> dict[str, Any]:
    """Inspect a parsed JSON payload for COCO structure and statistics."""
    if not isinstance(payload, dict):
        return {
            "is_coco": False,
            "json_type": type(payload).__name__,
        }

    is_coco = any(k in payload for k in ("images", "annotations", "categories"))
    if not is_coco:
        return {
            "is_coco": False,
            "json_type": "dict",
            "top_level_keys": sorted(str(k) for k in payload.keys())[:30],
        }

    images = payload.get("images")
    annotations = payload.get("annotations")
    categories = payload.get("categories")

    images_list = images if isinstance(images, list) else []
    anns_list = annotations if isinstance(annotations, list) else []
    cats_list = categories if isinstance(categories, list) else []

    cat_ann_counts: Counter[Any] = Counter()
    polygon_count = 0
    rle_count = 0
    bbox_only_count = 0
    no_bbox_no_seg_count = 0

    for ann in anns_list:
        if not isinstance(ann, dict):
            continue
        if "category_id" in ann:
            cat_ann_counts[ann["category_id"]] += 1

        seg = ann.get("segmentation")
        has_bbox = isinstance(ann.get("bbox"), list) and len(ann["bbox"]) == 4
        if isinstance(seg, list) and len(seg) > 0:
            polygon_count += 1
        elif isinstance(seg, dict) and seg:
            rle_count += 1
        elif has_bbox:
            bbox_only_count += 1
        else:
            no_bbox_no_seg_count += 1

    parsed_categories: list[dict[str, Any]] = []
    for cat in cats_list:
        if isinstance(cat, dict):
            cid = cat.get("id")
            parsed_categories.append(
                {
                    "id": cid,
                    "name": cat.get("name"),
                    "supercategory": cat.get("supercategory"),
                    "annotation_count": cat_ann_counts.get(cid, 0),
                }
            )

    sample_image = (
        dict(images_list[0])
        if images_list and isinstance(images_list[0], dict)
        else None
    )
    sample_annotation = (
        _sanitize_sample_annotation(anns_list[0])
        if anns_list and isinstance(anns_list[0], dict)
        else None
    )

    size_check = _check_coco_raw_vs_exif_sizes(
        images_list,
        json_path=json_path,
        ds_dir=ds_dir,
        rel_map=rel_map,
        base_map=base_map,
        sample_limit=size_sample_limit,
    )

    return {
        "is_coco": True,
        "images_count": len(images_list) if isinstance(images, list) else None,
        "annotations_count": (
            len(anns_list) if isinstance(annotations, list) else None
        ),
        "categories_count": (
            len(cats_list) if isinstance(categories, list) else None
        ),
        "categories": parsed_categories,
        "sample_image": sample_image,
        "sample_annotation": sample_annotation,
        "segmentation_polygon_count": polygon_count,
        "segmentation_rle_count": rle_count,
        "bbox_only_count": bbox_only_count,
        "no_bbox_no_seg_count": no_bbox_no_seg_count,
        "size_check": size_check,
    }


def inspect_json_file(
    json_path: Path,
    ds_dir: Path,
    rel_map: dict[str, Path],
    base_map: dict[str, list[Path]],
    size_sample_limit: int = DEFAULT_COCO_SIZE_SAMPLE_LIMIT,
) -> dict[str, Any]:
    """Load and summarize a JSON file on disk."""
    try:
        payload = json.loads(
            json_path.read_text(encoding="utf-8", errors="replace")
        )
        summary = summarize_coco_payload(
            payload,
            json_path=json_path,
            ds_dir=ds_dir,
            rel_map=rel_map,
            base_map=base_map,
            size_sample_limit=size_sample_limit,
        )
        summary["size_bytes"] = json_path.stat().st_size
        return summary
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"}


def inspect_visdrone_txt_files(
    txt_files: list[Path], ds_dir: Path
) -> dict[str, Any]:
    """Inspect VisDrone-DET `.txt` CSV annotation files."""
    empty_files = 0
    total_lines = 0
    valid_lines_score_gt_0 = 0
    ignored_lines_score_le_0 = 0
    malformed_lines = 0
    all_cat_counts: Counter[int] = Counter()
    valid_cat_counts: Counter[int] = Counter()
    sample_valid_lines: list[dict[str, str]] = []
    error_samples: list[dict[str, str]] = []

    for txt_path in txt_files:
        rel = txt_path.relative_to(ds_dir).as_posix()
        text = txt_path.read_text(encoding="utf-8", errors="replace")
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if not lines:
            empty_files += 1
            continue

        for line_no, raw_line in enumerate(lines, start=1):
            total_lines += 1
            cleaned = raw_line.rstrip(",").strip()
            parts = [p.strip() for p in cleaned.split(",")]
            if len(parts) < 6:
                malformed_lines += 1
                if len(error_samples) < 10:
                    error_samples.append(
                        {"file": rel, "line": f"L{line_no}: {raw_line}"}
                    )
                continue

            try:
                coords = [float(parts[i]) for i in range(4)]
                score = float(parts[4])
                cat_id = int(parts[5])
            except ValueError:
                malformed_lines += 1
                if len(error_samples) < 10:
                    error_samples.append(
                        {"file": rel, "line": f"L{line_no}: {raw_line}"}
                    )
                continue

            if not all(math.isfinite(v) for v in coords) or not math.isfinite(
                score
            ):
                malformed_lines += 1
                if len(error_samples) < 10:
                    error_samples.append(
                        {"file": rel, "line": f"L{line_no}: {raw_line}"}
                    )
                continue

            all_cat_counts[cat_id] += 1
            if score > 0:
                valid_lines_score_gt_0 += 1
                valid_cat_counts[cat_id] += 1
                if len(sample_valid_lines) < 3:
                    sample_valid_lines.append({"file": rel, "line": raw_line})
            else:
                ignored_lines_score_le_0 += 1

    cat_range_valid = {
        str(cid): valid_cat_counts.get(cid, 0) for cid in range(12)
    }
    extra_valid = {
        str(cid): cnt
        for cid, cnt in sorted(valid_cat_counts.items())
        if cid < 0 or cid > 11
    }

    return {
        "format": "visdrone_csv",
        "total_txt_files": len(txt_files),
        "empty_txt_files": empty_files,
        "total_lines": total_lines,
        "valid_lines_score_gt_0": valid_lines_score_gt_0,
        "ignored_lines_score_le_0": ignored_lines_score_le_0,
        "malformed_lines": malformed_lines,
        "category_counts_0_to_11_valid": cat_range_valid,
        "category_counts_out_of_range_valid": extra_valid,
        "category_counts_all_lines": {
            str(k): all_cat_counts[k] for k in sorted(all_cat_counts)
        },
        "category_names": {
            str(k): v for k, v in VISDRONE_CATEGORY_NAMES.items()
        },
        "sample_valid_lines": sample_valid_lines,
        "error_samples": error_samples,
    }


def inspect_exdark_txt_files(
    txt_files: list[Path], ds_dir: Path
) -> dict[str, Any]:
    """Inspect ExDark `.txt` files: file count, first 3 non-comment lines, token-0 counts."""
    files_with_annotations = 0
    empty_or_comment_only_files = 0
    comment_lines = 0
    non_comment_lines = 0
    sample_non_comment_lines: list[str] = []
    sample_non_comment_entries: list[dict[str, str]] = []
    class_label_counts: Counter[str] = Counter()

    for txt_path in txt_files:
        rel = txt_path.relative_to(ds_dir).as_posix()
        text = txt_path.read_text(encoding="utf-8", errors="replace")
        file_non_comment = 0

        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("%") or line.startswith("#"):
                comment_lines += 1
                continue

            file_non_comment += 1
            non_comment_lines += 1
            if len(sample_non_comment_lines) < 3:
                sample_non_comment_lines.append(line)
                sample_non_comment_entries.append({"file": rel, "line": line})

            tokens = line.split()
            if tokens:
                class_label_counts[tokens[0]] += 1

        if file_non_comment > 0:
            files_with_annotations += 1
        else:
            empty_or_comment_only_files += 1

    return {
        "format": "exdark_txt",
        "total_txt_files": len(txt_files),
        "files_with_annotations": files_with_annotations,
        "empty_or_comment_only_files": empty_or_comment_only_files,
        "comment_lines": comment_lines,
        "non_comment_lines": non_comment_lines,
        "sample_first_3_non_comment_lines": sample_non_comment_lines,
        "sample_non_comment_entries": sample_non_comment_entries,
        "class_label_counts_token0": dict(
            sorted(class_label_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        ),
    }


def inspect_generic_txt_files(
    txt_files: list[Path], ds_dir: Path
) -> dict[str, Any]:
    """Summarize non-VisDrone/non-ExDark `.txt` files (e.g. YOLO labels)."""
    empty_files = 0
    total_lines = 0
    token0_counts: Counter[str] = Counter()
    sample_lines: list[dict[str, str]] = []

    for txt_path in txt_files:
        rel = txt_path.relative_to(ds_dir).as_posix()
        lines = [
            ln.strip()
            for ln in txt_path.read_text(
                encoding="utf-8", errors="replace"
            ).splitlines()
            if ln.strip()
        ]
        if not lines:
            empty_files += 1
            continue
        for line in lines:
            total_lines += 1
            if len(sample_lines) < 3:
                sample_lines.append({"file": rel, "line": line})
            tokens = line.split()
            if tokens:
                token0_counts[tokens[0]] += 1

    return {
        "format": "generic_txt",
        "total_txt_files": len(txt_files),
        "empty_txt_files": empty_files,
        "total_lines": total_lines,
        "sample_lines": sample_lines,
        "token0_counts": dict(
            sorted(token0_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:30]
        ),
    }


def _load_plitterstreet_annotations_all(
    ds_dir: Path,
) -> tuple[str | None, Path | None, dict[str, Any] | None, list[str], str | None]:
    """Load `annotations_extracted/annotations/10_class_splits/annotations_all.json`."""
    exact_path = ds_dir / "annotations_extracted" / PLITTERSTREET_TARGET_REL
    disk_path = ds_dir / PLITTERSTREET_TARGET_REL

    for source_kind, cand in (
        ("annotations_extracted", exact_path),
        ("disk", disk_path),
    ):
        if cand.is_file():
            try:
                payload = json.loads(
                    cand.read_text(encoding="utf-8", errors="replace")
                )
                return (
                    f"{source_kind}:{cand.relative_to(ds_dir).as_posix()}",
                    cand,
                    payload,
                    [],
                    None,
                )
            except Exception as exc:  # noqa: BLE001
                return (
                    f"{source_kind}:{cand.relative_to(ds_dir).as_posix()}",
                    cand,
                    None,
                    [],
                    f"{type(exc).__name__}: {exc}",
                )

    ann_extracted_dir = ds_dir / "annotations_extracted"
    if ann_extracted_dir.is_dir():
        for current, _, files in walk_visible(ann_extracted_dir):
            if "annotations_all.json" in files:
                cand = current / "annotations_all.json"
                if cand.as_posix().endswith(PLITTERSTREET_TARGET_REL):
                    try:
                        payload = json.loads(
                            cand.read_text(encoding="utf-8", errors="replace")
                        )
                        return (
                            f"annotations_extracted:{cand.relative_to(ds_dir).as_posix()}",
                            cand,
                            payload,
                            [],
                            None,
                        )
                    except Exception as exc:  # noqa: BLE001
                        return (
                            f"annotations_extracted:{cand.relative_to(ds_dir).as_posix()}",
                            cand,
                            None,
                            [],
                            f"{type(exc).__name__}: {exc}",
                        )

    zip_path = ds_dir / "annotations.zip"
    if zip_path.is_file():
        try:
            with zipfile.ZipFile(zip_path, "r") as zf:
                json_entries = sorted(
                    name
                    for name in zf.namelist()
                    if not name.endswith("/")
                    and name.lower().endswith(".json")
                    and not any(is_ignored_name(p) for p in Path(name).parts)
                )
                target_entry = None
                for entry in json_entries:
                    norm = _normalize_rel_str(entry)
                    if norm == PLITTERSTREET_TARGET_REL or norm.endswith(
                        f"/{PLITTERSTREET_TARGET_REL}"
                    ):
                        target_entry = entry
                        break
                if target_entry is not None:
                    payload = json.loads(
                        zf.read(target_entry).decode("utf-8", errors="replace")
                    )
                    return (
                        f"annotations.zip:{target_entry}",
                        None,
                        payload,
                        json_entries,
                        None,
                    )
                return (
                    None,
                    None,
                    None,
                    json_entries,
                    f"{PLITTERSTREET_TARGET_REL} not found in annotations.zip",
                )
        except Exception as exc:  # noqa: BLE001
            return (
                None,
                None,
                None,
                [],
                f"annotations.zip read error: {type(exc).__name__}: {exc}",
            )

    return (
        None,
        None,
        None,
        [],
        "Neither annotations_extracted/ nor annotations.zip contains target JSON",
    )


def audit_plitterstreet(
    ds_dir: Path,
    image_files: list[Path],
    rel_map: dict[str, Path],
    base_map: dict[str, list[Path]],
    size_sample_limit: int = DEFAULT_COCO_SIZE_SAMPLE_LIMIT,
) -> dict[str, Any]:
    """Check `plitterstreet` `extracted/` images vs `annotations_all.json`."""
    extracted_dir = ds_dir / "extracted"
    ann_extracted_dir = ds_dir / "annotations_extracted"
    annotations_zip = ds_dir / "annotations.zip"

    source_desc, json_path, payload, zip_json_entries, load_err = (
        _load_plitterstreet_annotations_all(ds_dir)
    )

    extracted_images = [
        p
        for p in image_files
        if extracted_dir.is_dir() and extracted_dir in p.parents
    ]
    extracted_rel_set = {
        p.relative_to(extracted_dir).as_posix() for p in extracted_images
    }
    extracted_name_set = {p.name for p in extracted_images}
    anywhere_rel_set = set(rel_map.keys())
    anywhere_name_set = set(base_map.keys())

    result: dict[str, Any] = {
        "extracted_dir_present": extracted_dir.is_dir(),
        "extracted_dir_has_content": has_visible_content(extracted_dir),
        "annotations_extracted_present": ann_extracted_dir.is_dir(),
        "annotations_extracted_has_content": has_visible_content(ann_extracted_dir),
        "annotations_zip_present": annotations_zip.is_file(),
        "zip_json_entries": zip_json_entries,
        "target_json": f"annotations_extracted/{PLITTERSTREET_TARGET_REL}",
        "target_json_source": source_desc,
        "load_error": load_err,
        "extracted_image_files_count": len(extracted_images),
        "total_disk_image_files_count": len(image_files),
    }

    if not isinstance(payload, dict):
        return result

    result["coco_summary"] = summarize_coco_payload(
        payload,
        json_path=json_path,
        ds_dir=ds_dir,
        rel_map=rel_map,
        base_map=base_map,
        size_sample_limit=size_sample_limit,
    )

    images_list = payload.get("images", [])
    if not isinstance(images_list, list):
        result["load_error"] = "JSON `images` field is not a list"
        return result

    matched_rel_extracted = 0
    matched_base_extracted = 0
    matched_rel_anywhere = 0
    matched_base_anywhere = 0
    unmatched_samples: list[str] = []

    for img_entry in images_list:
        if not isinstance(img_entry, dict):
            continue
        file_name_raw = str(img_entry.get("file_name") or "")
        path_raw = str(img_entry.get("path") or "")
        candidates = [
            c
            for c in (
                _normalize_rel_str(file_name_raw),
                _normalize_rel_str(path_raw),
            )
            if c
        ]
        bases = [Path(c).name for c in candidates if Path(c).name]

        rel_hit_ext = any(c in extracted_rel_set for c in candidates)
        base_hit_ext = any(b in extracted_name_set for b in bases)
        rel_hit_any = any(c in anywhere_rel_set for c in candidates)
        base_hit_any = any(b in anywhere_name_set for b in bases)

        if rel_hit_ext:
            matched_rel_extracted += 1
        if base_hit_ext:
            matched_base_extracted += 1
        if rel_hit_any:
            matched_rel_anywhere += 1
        if base_hit_any:
            matched_base_anywhere += 1

        if not (base_hit_ext or base_hit_any) and len(unmatched_samples) < 10:
            unmatched_samples.append(file_name_raw or path_raw or "<empty>")

    result.update(
        {
            "json_image_entries": len(images_list),
            "matched_rel_path_in_extracted": matched_rel_extracted,
            "matched_basename_in_extracted": matched_base_extracted,
            "matched_rel_path_anywhere": matched_rel_anywhere,
            "matched_basename_anywhere": matched_base_anywhere,
            "unmatched_sample_file_names": unmatched_samples,
        }
    )
    return result


def audit_single_dataset(
    ds_dir: Path,
    verify_all: bool,
    health_sample_limit: int = DEFAULT_HEALTH_SAMPLE_LIMIT,
    coco_size_sample_limit: int = DEFAULT_COCO_SIZE_SAMPLE_LIMIT,
) -> dict[str, Any]:
    """Run full v3 audit on a single raw dataset directory."""
    if not has_visible_content(ds_dir):
        return {
            "name": ds_dir.name,
            "status": "MISSING",
            "path": str(ds_dir),
        }

    tree_summary = build_tree_summary(ds_dir, max_depth=3)

    json_files: list[Path] = []
    image_files: list[Path] = []
    txt_files: list[Path] = []
    ignored_txt_files: list[str] = []
    other_ext_counts: Counter[str] = Counter()

    for current, _, filenames in walk_visible(ds_dir):
        for fname in filenames:
            fpath = current / fname
            ext = fpath.suffix.lower()
            if ext == ".json":
                json_files.append(fpath)
            elif ext in IMAGE_EXTENSIONS:
                image_files.append(fpath)
            elif ext == ".txt":
                if fname.lower() in IGNORED_TXT_FILENAMES:
                    ignored_txt_files.append(fpath.relative_to(ds_dir).as_posix())
                else:
                    txt_files.append(fpath)
            else:
                other_ext_counts[ext or "<no_ext>"] += 1

    ext_counts: Counter[str] = Counter(p.suffix.lower() for p in image_files)
    sample_image_paths = [
        p.relative_to(ds_dir).as_posix() for p in sample_evenly(image_files, 10)
    ]

    image_health = check_image_health(
        image_files,
        ds_dir,
        verify_all=verify_all,
        sample_limit=health_sample_limit,
    )

    rel_map, base_map = _build_image_lookup(ds_dir, image_files)

    json_reports: dict[str, Any] = {}
    for jpath in sorted(json_files):
        rel = jpath.relative_to(ds_dir).as_posix()
        json_reports[rel] = inspect_json_file(
            jpath,
            ds_dir=ds_dir,
            rel_map=rel_map,
            base_map=base_map,
            size_sample_limit=coco_size_sample_limit,
        )

    if ds_dir.name == "visdrone_det":
        txt_report = inspect_visdrone_txt_files(txt_files, ds_dir)
    elif ds_dir.name == "exdark_hf":
        txt_report = inspect_exdark_txt_files(txt_files, ds_dir)
    elif txt_files:
        txt_report = inspect_generic_txt_files(txt_files, ds_dir)
    else:
        txt_report = None

    dataset_report: dict[str, Any] = {
        "name": ds_dir.name,
        "status": "PRESENT",
        "path": str(ds_dir),
        "tree_summary": tree_summary,
        "images": {
            "total": len(image_files),
            "by_extension": dict(sorted(ext_counts.items())),
            "sample_paths": sample_image_paths,
        },
        "image_health": image_health,
        "annotations": {
            "json_files": json_reports,
            "txt_annotations": txt_report,
            "ignored_txt_files": sorted(ignored_txt_files),
        },
        "other_extensions": dict(sorted(other_ext_counts.items())),
    }

    if ds_dir.name == "plitterstreet":
        dataset_report["plitterstreet_check"] = audit_plitterstreet(
            ds_dir=ds_dir,
            image_files=image_files,
            rel_map=rel_map,
            base_map=base_map,
            size_sample_limit=coco_size_sample_limit,
        )

    return dataset_report


def run_audit(
    raw_dir: Path,
    dataset_names: tuple[str, ...] = DATASET_NAMES,
    verify_all: bool = False,
    health_sample_limit: int = DEFAULT_HEALTH_SAMPLE_LIMIT,
    coco_size_sample_limit: int = DEFAULT_COCO_SIZE_SAMPLE_LIMIT,
) -> dict[str, Any]:
    """Audit all target v3 dataset subdirectories under `raw_dir`."""
    datasets: dict[str, Any] = {}
    for name in dataset_names:
        datasets[name] = audit_single_dataset(
            raw_dir / name,
            verify_all=verify_all,
            health_sample_limit=health_sample_limit,
            coco_size_sample_limit=coco_size_sample_limit,
        )

    present_count = sum(
        1 for ds in datasets.values() if ds.get("status") == "PRESENT"
    )
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_dir": str(raw_dir),
        "verify_all": verify_all,
        "health_sample_limit": None if verify_all else health_sample_limit,
        "coco_size_sample_limit": coco_size_sample_limit,
        "summary": {
            "total_target_datasets": len(dataset_names),
            "present": present_count,
            "missing": len(dataset_names) - present_count,
        },
        "datasets": datasets,
    }


def _format_coco_markdown(label: str, jinfo: dict[str, Any]) -> list[str]:
    """Render Markdown lines for a single COCO or non-COCO JSON report."""
    lines: list[str] = []
    if "error" in jinfo:
        lines.append(f"- JSON `{label}`: ERROR `{jinfo['error']}`")
        return lines
    if not jinfo.get("is_coco"):
        lines.append(
            f"- JSON `{label}`: non-COCO (`{jinfo.get('json_type')}`)"
        )
        return lines

    cat_summary = [
        f"{c.get('id')}:{c.get('name')}({c.get('annotation_count')})"
        for c in jinfo.get("categories", [])
    ]
    sc = jinfo.get("size_check", {})
    lines.append(
        f"- COCO JSON `{label}`: images={jinfo['images_count']}, "
        f"annotations={jinfo['annotations_count']}, "
        f"categories={jinfo['categories_count']}"
    )
    if cat_summary:
        lines.append(
            f"  - Categories (`id:name(count)`): `{cat_summary[:25]}`"
            + (f" (+{len(cat_summary) - 25} more)" if len(cat_summary) > 25 else "")
        )
    lines.append(
        f"  - Geometry: polygon={jinfo['segmentation_polygon_count']}, "
        f"rle={jinfo['segmentation_rle_count']}, "
        f"bbox_only={jinfo['bbox_only_count']}"
    )
    lines.append(
        f"  - Size check (sampled <= {sc.get('sample_limit')}): "
        f"found={sc.get('found_on_disk')}/{sc.get('sampled_entries')}, "
        f"raw_vs_exif_mismatch={sc.get('raw_vs_exif_size_mismatch_count')}, "
        f"json_vs_raw_mismatch={sc.get('json_vs_raw_size_mismatch_count')}, "
        f"json_vs_exif_mismatch={sc.get('json_vs_exif_size_mismatch_count')}"
    )
    return lines


def format_markdown_report(report: dict[str, Any]) -> str:
    """Format the v3 audit JSON payload as a Markdown report."""
    health_mode = (
        "verify-all"
        if report["verify_all"]
        else f"sampled <= {report['health_sample_limit']}"
    )
    lines: list[str] = [
        "# Raw Dataset Audit v3",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Raw Dir:** `{report['raw_dir']}`",
        f"- **Image Health Mode:** `{health_mode}`",
        (
            f"- **Datasets Present:** {report['summary']['present']} / "
            f"{report['summary']['total_target_datasets']}"
        ),
        "",
        "## Overview",
        "",
        "| Dataset | Status | Images | Corrupt (Checked) | EXIF!=1 (Checked) | JSON Files | Txt Files |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    for name, ds in report["datasets"].items():
        if ds["status"] != "PRESENT":
            lines.append(
                f"| `{name}` | MISSING | 0 | 0 / 0 | 0 | 0 | 0 |"
            )
            continue
        imgs = ds["images"]
        hlth = ds["image_health"]
        anns = ds["annotations"]
        txt_count = (
            anns["txt_annotations"]["total_txt_files"]
            if anns["txt_annotations"] is not None
            else 0
        )
        lines.append(
            f"| `{name}` | PRESENT | {imgs['total']:,} | "
            f"{hlth['corrupt_images']} / {hlth['checked_images']} | "
            f"{hlth['exif_oriented_count']} | "
            f"{len(anns['json_files'])} | {txt_count:,} |"
        )

    for name, ds in report["datasets"].items():
        lines.extend(["", f"## `{name}`", ""])
        if ds["status"] != "PRESENT":
            lines.append(f"- **Status:** `MISSING` (`{ds['path']}`)")
            continue

        imgs = ds["images"]
        hlth = ds["image_health"]
        anns = ds["annotations"]

        lines.append("### Directory Tree (depth <= 3)")
        lines.append("```text")
        for node in ds["tree_summary"][:40]:
            indent = "  " * node["depth"]
            ext_str = ", ".join(
                f"{ext}:{cnt}"
                for ext, cnt in list(node["direct_extensions"].items())[:5]
            )
            file_info = (
                f"({node['direct_file_count']} files: {ext_str})"
                if node["direct_file_count"]
                else "(0 files)"
            )
            lines.append(f"{indent}{node['path']}/ {file_info}")
        if len(ds["tree_summary"]) > 40:
            lines.append(f"... ({len(ds['tree_summary']) - 40} more directories)")
        lines.append("```")

        lines.append("### Images & Health")
        lines.append(
            f"- **Images:** {imgs['total']:,} | **By ext:** `{imgs['by_extension']}`"
        )
        lines.append(f"- **Sample paths:** `{imgs['sample_paths'][:5]}`")
        lines.append(
            f"- **Checked:** {hlth['checked_images']:,} / {hlth['total_images']:,} "
            f"({hlth['mode']}) | **Corrupt:** {hlth['corrupt_images']} | "
            f"**EXIF != 1:** {hlth['exif_oriented_count']} "
            f"(`{hlth['exif_orientation_counts']}`)"
        )
        lines.append(
            f"- **Resolution buckets:** `{hlth['resolution_buckets']}` | "
            f"**W range:** `{hlth['width_range']}` | "
            f"**H range:** `{hlth['height_range']}`"
        )

        lines.append("### Annotations")
        if anns["json_files"]:
            for jpath, jinfo in anns["json_files"].items():
                lines.extend(_format_coco_markdown(jpath, jinfo))
        else:
            lines.append("- JSON files: none")

        txt_info = anns["txt_annotations"]
        if txt_info is not None:
            fmt = txt_info["format"]
            if fmt == "visdrone_csv":
                lines.append(
                    f"- VisDrone `.txt`: files={txt_info['total_txt_files']:,}, "
                    f"empty={txt_info['empty_txt_files']:,}, "
                    f"valid(score>0)={txt_info['valid_lines_score_gt_0']:,}, "
                    f"ignored(score<=0)={txt_info['ignored_lines_score_le_0']:,}, "
                    f"malformed={txt_info['malformed_lines']:,}"
                )
                lines.append(
                    f"  - Category counts (0..11, score>0): "
                    f"`{txt_info['category_counts_0_to_11_valid']}`"
                )
            elif fmt == "exdark_txt":
                lines.append(
                    f"- ExDark `.txt`: files={txt_info['total_txt_files']:,}, "
                    f"annotated_files={txt_info['files_with_annotations']:,}, "
                    f"non_comment_lines={txt_info['non_comment_lines']:,}, "
                    f"comment_lines={txt_info['comment_lines']:,}"
                )
                lines.append(
                    f"  - Sample first 3 non-comment lines: "
                    f"`{txt_info['sample_first_3_non_comment_lines']}`"
                )
                lines.append(
                    f"  - Class label counts (token 0): "
                    f"`{txt_info['class_label_counts_token0']}`"
                )
            else:
                lines.append(
                    f"- Generic `.txt`: files={txt_info['total_txt_files']:,}, "
                    f"lines={txt_info['total_lines']:,}, "
                    f"token0_top=`{txt_info['token0_counts']}`"
                )
        else:
            lines.append("- `.txt` annotations: none")

        if "plitterstreet_check" in ds:
            pc = ds["plitterstreet_check"]
            lines.append("### Plitterstreet Extracted vs Annotations Check")
            lines.append(
                f"- **extracted/:** present={pc['extracted_dir_present']} "
                f"(has_content={pc['extracted_dir_has_content']}) | "
                f"**annotations_extracted/:** present={pc['annotations_extracted_present']} "
                f"(has_content={pc['annotations_extracted_has_content']}) | "
                f"**annotations.zip:** {pc['annotations_zip_present']}"
            )
            lines.append(
                f"- **Target JSON source:** `{pc['target_json_source']}` | "
                f"**Load error:** `{pc['load_error']}`"
            )
            if "json_image_entries" in pc:
                lines.append(
                    f"- **JSON image entries:** {pc['json_image_entries']:,} | "
                    f"**Extracted images:** {pc['extracted_image_files_count']:,} | "
                    f"**Total disk images:** {pc['total_disk_image_files_count']:,}"
                )
                lines.append(
                    f"- **Matched in `extracted/`:** "
                    f"rel={pc['matched_rel_path_in_extracted']:,}, "
                    f"basename={pc['matched_basename_in_extracted']:,}"
                )
                lines.append(
                    f"- **Matched anywhere:** "
                    f"rel={pc['matched_rel_path_anywhere']:,}, "
                    f"basename={pc['matched_basename_anywhere']:,}"
                )

    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Audit candidate v3 raw datasets (stdlib + PIL.Image only)."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help=f"Root directory containing raw datasets (default: {DEFAULT_RAW_DIR})",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=DEFAULT_JSON_OUT,
        help=f"Output path for JSON report (default: {DEFAULT_JSON_OUT})",
    )
    parser.add_argument(
        "--md-out",
        type=Path,
        default=None,
        help="Optional output path to save the Markdown summary report.",
    )
    parser.add_argument(
        "--verify-all",
        action="store_true",
        help=(
            "Verify every image via PIL.Image.verify() instead of sampling up to "
            f"{DEFAULT_HEALTH_SAMPLE_LIMIT} evenly per dataset."
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = parse_args(argv)
    report = run_audit(
        raw_dir=args.raw_dir,
        dataset_names=DATASET_NAMES,
        verify_all=args.verify_all,
    )

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    md_text = format_markdown_report(report)
    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md_text, encoding="utf-8")

    print(md_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
