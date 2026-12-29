"""Dataset audit v2 CLI for candidate raw datasets in `data/raw_datasets`.

Scans the six target raw datasets (`uavvaste_zenodo`, `taco_kaggle`,
`waste_detection_yolo`, `garbage_detection_6cls`, `garbage_dataset_plusyaml`,
and `plitterstreet`), gracefully skipping missing/empty directories as
`"MISSING"`, and emits a structured JSON report plus Markdown summary.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
from typing import Any
import zipfile

from PIL import Image

DEFAULT_RAW_DIR = Path("/Volumes/T7/hobbies/litter-edge-ml/data/raw_datasets")
DEFAULT_JSON_OUT = Path("/Volumes/T7/hobbies/litter-edge-ml/docs/dataset_audit_v2.json")

DATASET_NAMES: tuple[str, ...] = (
    "uavvaste_zenodo",
    "taco_kaggle",
    "waste_detection_yolo",
    "garbage_detection_6cls",
    "garbage_dataset_plusyaml",
    "plitterstreet",
)

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
)
IGNORED_LABEL_FILENAMES: frozenset[str] = frozenset(
    {"classes.txt", "readme.txt", "notes.txt", "requirements.txt"}
)
PAIRING_IGNORED_DIR_PARTS: frozenset[str] = frozenset(
    {"images", "labels", "image", "label"}
)
RF_SUFFIX_RE = re.compile(r"\.rf\.[0-9a-fA-F]+$")
DEFAULT_HEALTH_SAMPLE_LIMIT = 1000
PLITTERSTREET_TARGET_JSON = "annotations/10_class_splits/annotations_all.json"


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
    """Return True if `root` exists and contains at least one visible file or subdir."""
    if not root.is_dir():
        return False
    for _, dirnames, filenames in walk_visible(root):
        if dirnames or filenames:
            return True
    return False


def build_tree_summary(root: Path, max_depth: int = 3) -> list[dict[str, Any]]:
    """Summarize directory structure up to `max_depth`, skipping dotfiles/`__MACOSX`."""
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


def _strip_yaml_comment(line: str) -> str:
    """Strip unquoted `#` comments from a YAML line."""
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx].rstrip()
    return line.rstrip()


def _split_inline_yaml_list(inner: str) -> list[str]:
    """Split a YAML inline list body respecting single/double quotes."""
    items: list[str] = []
    buf: list[str] = []
    in_single = False
    in_double = False
    for ch in inner:
        if ch == "'" and not in_double:
            in_single = not in_single
            buf.append(ch)
        elif ch == '"' and not in_single:
            in_double = not in_double
            buf.append(ch)
        elif ch == "," and not in_single and not in_double:
            token = "".join(buf).strip().strip("'\"")
            if token:
                items.append(token)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip().strip("'\"")
    if tail:
        items.append(tail)
    return items


def parse_yaml_metadata(yaml_path: Path) -> dict[str, Any]:
    """Parse YOLO YAML metadata (`nc`, `names`, split paths) via stdlib only."""
    result: dict[str, Any] = {
        "nc": None,
        "names": {},
        "splits": {},
        "path": None,
    }
    text = yaml_path.read_text(encoding="utf-8", errors="replace")
    names_list: list[str] = []
    in_names_block = False
    names_indent = -1

    for raw_line in text.splitlines():
        cleaned = _strip_yaml_comment(raw_line)
        stripped = cleaned.strip()
        if not stripped:
            continue

        indent = len(cleaned) - len(cleaned.lstrip(" \t"))
        if in_names_block and indent <= names_indent and not stripped.startswith("-"):
            in_names_block = False

        if in_names_block:
            item_match = re.match(r"^-\s*(.+)$", stripped)
            if item_match:
                names_list.append(item_match.group(1).strip().strip("'\""))
                continue
            dict_match = re.match(r"^['\"]?(\d+)['\"]?\s*:\s*(.+)$", stripped)
            if dict_match:
                result["names"][dict_match.group(1)] = (
                    dict_match.group(2).strip().strip("'\"")
                )
                continue
            in_names_block = False

        nc_match = re.match(r"^nc\s*:\s*(\d+)\s*$", stripped)
        if nc_match:
            result["nc"] = int(nc_match.group(1))
            continue

        inline_names = re.match(r"^names\s*:\s*\[(.*)\]\s*$", stripped)
        if inline_names:
            names_list.extend(_split_inline_yaml_list(inline_names.group(1).strip()))
            continue

        if re.match(r"^names\s*:\s*$", stripped):
            in_names_block = True
            names_indent = indent
            continue

        kv_match = re.match(r"^(path|train|val|test)\s*:\s*(.+)$", stripped)
        if kv_match:
            key, val = kv_match.group(1), kv_match.group(2).strip().strip("'\"")
            if key == "path":
                result["path"] = val
            else:
                result["splits"][key] = val

    if names_list and not result["names"]:
        result["names"] = {str(idx): name for idx, name in enumerate(names_list)}

    if result["nc"] is None and result["names"]:
        result["nc"] = len(result["names"])

    return result


def summarize_coco_payload(payload: Any) -> dict[str, Any]:
    """Summarize a parsed JSON payload, extracting COCO counts if applicable."""
    if not isinstance(payload, dict):
        return {
            "is_coco": False,
            "json_type": type(payload).__name__,
            "length": len(payload) if isinstance(payload, list) else None,
        }

    images = payload.get("images")
    annotations = payload.get("annotations")
    categories = payload.get("categories")
    is_coco = any(
        isinstance(field, list) for field in (images, annotations, categories)
    )
    if not is_coco:
        return {
            "is_coco": False,
            "json_type": "dict",
            "top_level_keys": sorted(str(k) for k in payload.keys())[:25],
        }

    parsed_categories: list[dict[str, Any]] = []
    if isinstance(categories, list):
        for cat in categories:
            if isinstance(cat, dict):
                parsed_categories.append(
                    {
                        "id": cat.get("id"),
                        "name": cat.get("name"),
                        "supercategory": cat.get("supercategory"),
                    }
                )

    return {
        "is_coco": True,
        "images_count": len(images) if isinstance(images, list) else None,
        "annotations_count": (
            len(annotations) if isinstance(annotations, list) else None
        ),
        "categories_count": len(categories) if isinstance(categories, list) else None,
        "categories": parsed_categories,
    }


def inspect_json_file(json_path: Path) -> dict[str, Any]:
    """Load and summarize a JSON file from disk."""
    try:
        payload = json.loads(json_path.read_text(encoding="utf-8", errors="replace"))
        summary = summarize_coco_payload(payload)
        summary["size_bytes"] = json_path.stat().st_size
        return summary
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"}


def canonical_rf_stem(stem: str) -> tuple[str, bool]:
    """Strip Roboflow `.rf.<hex>` suffix from a filename stem."""
    if RF_SUFFIX_RE.search(stem):
        return RF_SUFFIX_RE.sub("", stem), True
    return stem, False


def normalized_pair_key(rel_path: Path) -> tuple[str, ...]:
    """Build layout-agnostic key for image/label matching across YOLO conventions."""
    parent_parts = tuple(
        part
        for part in rel_path.parent.parts
        if part.lower() not in PAIRING_IGNORED_DIR_PARTS
    )
    return parent_parts + (rel_path.stem,)


def parse_yolo_label_file(label_path: Path) -> dict[str, Any]:
    """Parse a YOLO `.txt` label file distinguishing bbox, polygon, malformed, and OOB."""
    text = label_path.read_text(encoding="utf-8", errors="replace")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return {
            "is_empty": True,
            "total_lines": 0,
            "bbox_lines": 0,
            "polygon_lines": 0,
            "malformed_lines": 0,
            "oob_boxes": 0,
            "oob_polygons": 0,
            "class_counts": Counter(),
            "bbox_class_counts": Counter(),
            "polygon_class_counts": Counter(),
            "errors": [],
        }

    bbox_lines = 0
    polygon_lines = 0
    malformed_lines = 0
    oob_boxes = 0
    oob_polygons = 0
    class_counts: Counter[int] = Counter()
    bbox_class_counts: Counter[int] = Counter()
    polygon_class_counts: Counter[int] = Counter()
    errors: list[str] = []

    for line_no, line in enumerate(lines, start=1):
        tokens = line.split()
        token_count = len(tokens)
        is_bbox = token_count == 5
        is_polygon = token_count >= 7 and token_count % 2 == 1

        if not (is_bbox or is_polygon):
            malformed_lines += 1
            if len(errors) < 10:
                errors.append(
                    f"L{line_no}: invalid token count {token_count}"
                )
            continue

        try:
            cls_id = int(tokens[0])
            coords = [float(tok) for tok in tokens[1:]]
        except ValueError:
            malformed_lines += 1
            if len(errors) < 10:
                errors.append(f"L{line_no}: non-numeric token")
            continue

        if cls_id < 0 or not all(math.isfinite(v) for v in coords):
            malformed_lines += 1
            if len(errors) < 10:
                errors.append(f"L{line_no}: negative class ID or non-finite coords")
            continue

        class_counts[cls_id] += 1
        if is_bbox:
            bbox_lines += 1
            bbox_class_counts[cls_id] += 1
            cx, cy, w, h = coords
            in_bounds = (
                0.0 <= cx <= 1.0
                and 0.0 <= cy <= 1.0
                and 0.0 < w <= 1.0
                and 0.0 < h <= 1.0
            )
            if not in_bounds:
                oob_boxes += 1
                if len(errors) < 10:
                    errors.append(f"L{line_no}: OOB bbox ({cx}, {cy}, {w}, {h})")
        else:
            polygon_lines += 1
            polygon_class_counts[cls_id] += 1
            if any(v < 0.0 or v > 1.0 for v in coords):
                oob_polygons += 1
                if len(errors) < 10:
                    errors.append(f"L{line_no}: OOB polygon vertex")

    return {
        "is_empty": False,
        "total_lines": len(lines),
        "bbox_lines": bbox_lines,
        "polygon_lines": polygon_lines,
        "malformed_lines": malformed_lines,
        "oob_boxes": oob_boxes,
        "oob_polygons": oob_polygons,
        "class_counts": class_counts,
        "bbox_class_counts": bbox_class_counts,
        "polygon_class_counts": polygon_class_counts,
        "errors": errors,
    }


def sample_evenly(items: list[Path], limit: int) -> list[Path]:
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


def check_image_health(
    image_paths: list[Path],
    root: Path,
    verify_all: bool,
    sample_limit: int = DEFAULT_HEALTH_SAMPLE_LIMIT,
) -> dict[str, Any]:
    """Check resolution distribution and `PIL.Image.verify()` health."""
    if not image_paths:
        return {
            "mode": "all" if verify_all else f"sampled(<= {sample_limit})",
            "total_images": 0,
            "checked_images": 0,
            "valid_images": 0,
            "corrupt_images": 0,
            "corrupt_samples": [],
            "resolution_buckets": {},
            "top_resolutions": [],
            "width_range": None,
            "height_range": None,
        }

    targets = (
        list(image_paths)
        if verify_all
        else sample_evenly(image_paths, sample_limit)
    )

    bucket_counts: Counter[str] = Counter()
    exact_res_counts: Counter[str] = Counter()
    corrupt_samples: list[dict[str, str]] = []
    valid_count = 0
    corrupt_count = 0
    widths: list[int] = []
    heights: list[int] = []

    for img_path in targets:
        rel = img_path.relative_to(root).as_posix()
        try:
            with Image.open(img_path) as img:
                w, h = img.size
                img.verify()
            valid_count += 1
            widths.append(w)
            heights.append(h)
            bucket_counts[resolution_bucket(w, h)] += 1
            exact_res_counts[f"{w}x{h}"] += 1
        except Exception as exc:  # noqa: BLE001
            corrupt_count += 1
            if len(corrupt_samples) < 50:
                corrupt_samples.append(
                    {"file": rel, "error": f"{type(exc).__name__}: {exc}"}
                )

    ordered_buckets = [
        "<320",
        "320-639",
        "640-1023",
        "1024-1919",
        ">=1920",
    ]
    bucket_dict = {
        b: bucket_counts[b] for b in ordered_buckets if bucket_counts[b] > 0
    }

    return {
        "mode": "all" if verify_all else f"sampled(<= {sample_limit})",
        "total_images": len(image_paths),
        "checked_images": len(targets),
        "valid_images": valid_count,
        "corrupt_images": corrupt_count,
        "corrupt_samples": corrupt_samples,
        "resolution_buckets": bucket_dict,
        "top_resolutions": [
            {"resolution": res, "count": cnt}
            for res, cnt in exact_res_counts.most_common(10)
        ],
        "width_range": [min(widths), max(widths)] if widths else None,
        "height_range": [min(heights), max(heights)] if heights else None,
    }


def _normalize_rel_str(raw: str) -> str:
    """Normalize a JSON relative path string for matching."""
    cleaned = raw.strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned.lstrip("/")


def _load_plitterstreet_annotations_all(
    ds_dir: Path,
) -> tuple[str | None, dict[str, Any] | None, list[str], str | None]:
    """Locate and load `annotations/10_class_splits/annotations_all.json`.

    Returns `(source_desc, parsed_json, zip_json_entries, error_msg)`.
    """
    candidates = [
        (
            "annotations_extracted",
            ds_dir / "annotations_extracted" / PLITTERSTREET_TARGET_JSON,
        ),
        ("disk", ds_dir / PLITTERSTREET_TARGET_JSON),
    ]
    for source_kind, path in candidates:
        if path.is_file():
            try:
                payload = json.loads(
                    path.read_text(encoding="utf-8", errors="replace")
                )
                return f"{source_kind}:{path.relative_to(ds_dir).as_posix()}", payload, [], None
            except Exception as exc:  # noqa: BLE001
                return (
                    f"{source_kind}:{path.relative_to(ds_dir).as_posix()}",
                    None,
                    [],
                    f"{type(exc).__name__}: {exc}",
                )

    # Fallback: search under annotations_extracted/ in case zip extracted with extra prefix
    extracted_ann_dir = ds_dir / "annotations_extracted"
    if extracted_ann_dir.is_dir():
        for current, _, files in walk_visible(extracted_ann_dir):
            if "annotations_all.json" in files:
                cand = current / "annotations_all.json"
                if cand.as_posix().endswith(PLITTERSTREET_TARGET_JSON):
                    try:
                        payload = json.loads(
                            cand.read_text(encoding="utf-8", errors="replace")
                        )
                        return (
                            f"annotations_extracted:{cand.relative_to(ds_dir).as_posix()}",
                            payload,
                            [],
                            None,
                        )
                    except Exception as exc:  # noqa: BLE001
                        return (
                            f"annotations_extracted:{cand.relative_to(ds_dir).as_posix()}",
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
                    if norm == PLITTERSTREET_TARGET_JSON or norm.endswith(
                        f"/{PLITTERSTREET_TARGET_JSON}"
                    ):
                        target_entry = entry
                        break
                if target_entry is not None:
                    payload = json.loads(
                        zf.read(target_entry).decode("utf-8", errors="replace")
                    )
                    return (
                        f"annotations.zip:{target_entry}",
                        payload,
                        json_entries,
                        None,
                    )
                return None, None, json_entries, f"{PLITTERSTREET_TARGET_JSON} not found inside annotations.zip"
        except Exception as exc:  # noqa: BLE001
            return None, None, [], f"annotations.zip read error: {type(exc).__name__}: {exc}"

    return None, None, [], "Neither annotations_extracted/ nor annotations.zip contains target JSON"


def audit_plitterstreet_annotations(
    ds_dir: Path, all_images: list[Path]
) -> dict[str, Any]:
    """Check `plitterstreet` `annotations_all.json` entries against extracted disk images."""
    extracted_dir = ds_dir / "extracted"
    annotations_extracted_dir = ds_dir / "annotations_extracted"
    annotations_zip = ds_dir / "annotations.zip"

    source_desc, payload, zip_json_entries, load_err = (
        _load_plitterstreet_annotations_all(ds_dir)
    )

    extracted_images = [
        p
        for p in all_images
        if extracted_dir.is_dir() and extracted_dir in p.parents
    ]
    extracted_rel_set = {
        p.relative_to(extracted_dir).as_posix() for p in extracted_images
    }
    extracted_name_set = {p.name for p in extracted_images}

    anywhere_rel_set = {p.relative_to(ds_dir).as_posix() for p in all_images}
    anywhere_name_set = {p.name for p in all_images}

    result: dict[str, Any] = {
        "annotations_zip_present": annotations_zip.is_file(),
        "annotations_extracted_present": annotations_extracted_dir.is_dir(),
        "extracted_dir_present": extracted_dir.is_dir(),
        "zip_json_entries": zip_json_entries,
        "target_json": PLITTERSTREET_TARGET_JSON,
        "target_json_source": source_desc,
        "load_error": load_err,
        "extracted_image_files_count": len(extracted_images),
        "total_disk_image_files_count": len(all_images),
    }

    if not isinstance(payload, dict):
        return result

    coco_summary = summarize_coco_payload(payload)
    result["coco_summary"] = coco_summary

    images_list = payload.get("images", [])
    if not isinstance(images_list, list):
        result["load_error"] = "JSON `images` field is not a list"
        return result

    matched_rel_extracted = 0
    matched_base_extracted = 0
    matched_rel_anywhere = 0
    matched_base_anywhere = 0
    unmatched_samples: list[str] = []
    sample_entries: list[dict[str, Any]] = []

    for idx, img_entry in enumerate(images_list):
        if not isinstance(img_entry, dict):
            continue
        file_name_raw = str(img_entry.get("file_name") or "")
        path_raw = str(img_entry.get("path") or "")
        norm_fn = _normalize_rel_str(file_name_raw)
        norm_path = _normalize_rel_str(path_raw)

        if idx < 5:
            sample_entries.append(
                {
                    "id": img_entry.get("id"),
                    "file_name": file_name_raw or None,
                    "path": path_raw or None,
                }
            )

        candidate_rels = [c for c in (norm_fn, norm_path) if c]
        candidate_bases = [Path(c).name for c in candidate_rels if Path(c).name]

        rel_hit_ext = any(c in extracted_rel_set for c in candidate_rels)
        base_hit_ext = any(b in extracted_name_set for b in candidate_bases)
        rel_hit_any = any(c in anywhere_rel_set for c in candidate_rels)
        base_hit_any = any(b in anywhere_name_set for b in candidate_bases)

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
            "sample_json_image_entries": sample_entries,
            "unmatched_sample_file_names": unmatched_samples,
        }
    )
    return result


def audit_single_dataset(
    ds_dir: Path,
    verify_all: bool,
    health_sample_limit: int = DEFAULT_HEALTH_SAMPLE_LIMIT,
) -> dict[str, Any]:
    """Run full audit for a single raw dataset directory."""
    if not has_visible_content(ds_dir):
        return {
            "name": ds_dir.name,
            "status": "MISSING",
            "path": str(ds_dir),
        }

    tree_summary = build_tree_summary(ds_dir, max_depth=3)

    yaml_files: list[Path] = []
    json_files: list[Path] = []
    image_files: list[Path] = []
    label_files: list[Path] = []
    ignored_txt_files: list[str] = []
    other_ext_counts: Counter[str] = Counter()

    for current, _, filenames in walk_visible(ds_dir):
        for fname in filenames:
            fpath = current / fname
            ext = fpath.suffix.lower()
            if ext in {".yaml", ".yml"}:
                yaml_files.append(fpath)
            elif ext == ".json":
                json_files.append(fpath)
            elif ext in IMAGE_EXTENSIONS:
                image_files.append(fpath)
            elif ext == ".txt":
                if fname.lower() in IGNORED_LABEL_FILENAMES:
                    ignored_txt_files.append(fpath.relative_to(ds_dir).as_posix())
                else:
                    label_files.append(fpath)
            else:
                other_ext_counts[ext or "<no_ext>"] += 1

    yaml_metadata = {
        p.relative_to(ds_dir).as_posix(): parse_yaml_metadata(p)
        for p in sorted(yaml_files)
    }
    json_metadata = {
        p.relative_to(ds_dir).as_posix(): inspect_json_file(p)
        for p in sorted(json_files)
    }

    # Image counts & Roboflow augmentation analysis
    ext_counts: Counter[str] = Counter()
    rf_augmented_count = 0
    canonical_stems: set[str] = set()
    canonical_stem_counts: Counter[str] = Counter()
    image_key_to_rels: dict[tuple[str, ...], list[str]] = defaultdict(list)

    for img_path in image_files:
        ext_counts[img_path.suffix.lower()] += 1
        rel = img_path.relative_to(ds_dir)
        canon, is_rf = canonical_rf_stem(img_path.stem)
        if is_rf:
            rf_augmented_count += 1
        canonical_stems.add(canon)
        canonical_stem_counts[canon] += 1
        image_key_to_rels[normalized_pair_key(rel)].append(rel.as_posix())

    sample_image_paths = [
        p.relative_to(ds_dir).as_posix()
        for p in sample_evenly(image_files, 10)
    ]

    # Label .txt parsing & pairing
    empty_label_files = 0
    bbox_lines = 0
    polygon_lines = 0
    malformed_lines = 0
    oob_boxes = 0
    oob_polygons = 0
    total_class_counts: Counter[int] = Counter()
    bbox_class_counts: Counter[int] = Counter()
    polygon_class_counts: Counter[int] = Counter()
    label_error_samples: list[dict[str, Any]] = []
    label_key_to_rels: dict[tuple[str, ...], list[str]] = defaultdict(list)

    for lbl_path in label_files:
        rel = lbl_path.relative_to(ds_dir)
        label_key_to_rels[normalized_pair_key(rel)].append(rel.as_posix())
        parsed = parse_yolo_label_file(lbl_path)
        if parsed["is_empty"]:
            empty_label_files += 1
        bbox_lines += parsed["bbox_lines"]
        polygon_lines += parsed["polygon_lines"]
        malformed_lines += parsed["malformed_lines"]
        oob_boxes += parsed["oob_boxes"]
        oob_polygons += parsed["oob_polygons"]
        total_class_counts.update(parsed["class_counts"])
        bbox_class_counts.update(parsed["bbox_class_counts"])
        polygon_class_counts.update(parsed["polygon_class_counts"])
        if parsed["errors"] and len(label_error_samples) < 25:
            label_error_samples.append(
                {
                    "file": rel.as_posix(),
                    "errors": parsed["errors"][:5],
                }
            )

    image_keys = set(image_key_to_rels.keys())
    label_keys = set(label_key_to_rels.keys())
    missing_label_keys = sorted(image_keys - label_keys)
    orphan_label_keys = sorted(label_keys - image_keys)

    missing_labels_count = sum(len(image_key_to_rels[k]) for k in missing_label_keys)
    orphan_labels_count = sum(len(label_key_to_rels[k]) for k in orphan_label_keys)
    missing_label_samples = [
        image_key_to_rels[k][0] for k in missing_label_keys[:10]
    ]
    orphan_label_samples = [
        label_key_to_rels[k][0] for k in orphan_label_keys[:10]
    ]

    health = check_image_health(
        image_files,
        ds_dir,
        verify_all=verify_all,
        sample_limit=health_sample_limit,
    )

    dataset_report: dict[str, Any] = {
        "name": ds_dir.name,
        "status": "PRESENT",
        "path": str(ds_dir),
        "tree_summary": tree_summary,
        "metadata": {
            "yaml_files": yaml_metadata,
            "json_files": json_metadata,
        },
        "images": {
            "total": len(image_files),
            "by_extension": dict(sorted(ext_counts.items())),
            "sample_filenames": sample_image_paths,
            "rf_augmented_count": rf_augmented_count,
            "unique_canonical_stems": len(canonical_stems),
            "stems_with_multiple_images": sum(
                1 for cnt in canonical_stem_counts.values() if cnt > 1
            ),
        },
        "labels": {
            "total_label_files": len(label_files),
            "ignored_txt_files": sorted(ignored_txt_files),
            "empty_label_files": empty_label_files,
            "missing_labels": missing_labels_count,
            "missing_label_samples": missing_label_samples,
            "orphan_labels": orphan_labels_count,
            "orphan_label_samples": orphan_label_samples,
            "bbox_lines": bbox_lines,
            "polygon_lines": polygon_lines,
            "malformed_lines": malformed_lines,
            "oob_boxes": oob_boxes,
            "oob_polygons": oob_polygons,
            "class_counts": {
                str(k): total_class_counts[k] for k in sorted(total_class_counts)
            },
            "bbox_class_counts": {
                str(k): bbox_class_counts[k] for k in sorted(bbox_class_counts)
            },
            "polygon_class_counts": {
                str(k): polygon_class_counts[k]
                for k in sorted(polygon_class_counts)
            },
            "error_samples": label_error_samples,
        },
        "image_health": health,
        "other_extensions": dict(sorted(other_ext_counts.items())),
    }

    if ds_dir.name == "plitterstreet":
        dataset_report["plitterstreet_check"] = audit_plitterstreet_annotations(
            ds_dir, image_files
        )

    return dataset_report


def run_audit(
    raw_dir: Path,
    dataset_names: tuple[str, ...] = DATASET_NAMES,
    verify_all: bool = False,
    health_sample_limit: int = DEFAULT_HEALTH_SAMPLE_LIMIT,
) -> dict[str, Any]:
    """Audit all target dataset subdirectories under `raw_dir`."""
    datasets: dict[str, Any] = {}
    for name in dataset_names:
        datasets[name] = audit_single_dataset(
            raw_dir / name,
            verify_all=verify_all,
            health_sample_limit=health_sample_limit,
        )

    present_count = sum(
        1 for d in datasets.values() if d.get("status") == "PRESENT"
    )
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_dir": str(raw_dir),
        "verify_all": verify_all,
        "health_sample_limit": None if verify_all else health_sample_limit,
        "summary": {
            "total_target_datasets": len(dataset_names),
            "present": present_count,
            "missing": len(dataset_names) - present_count,
        },
        "datasets": datasets,
    }


def format_markdown_report(report: dict[str, Any]) -> str:
    """Format the v2 audit JSON payload as a readable Markdown report."""
    health_mode = (
        "verify-all"
        if report["verify_all"]
        else f"sampled <= {report['health_sample_limit']}"
    )
    lines: list[str] = [
        "# Raw Dataset Audit v2",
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
        "| Dataset | Status | Images | `.rf.` Copies | Unique Stems | Label `.txt` | BBox Lines | Poly Lines | Corrupt (Checked) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for name, ds in report["datasets"].items():
        if ds["status"] != "PRESENT":
            lines.append(
                f"| `{name}` | MISSING | 0 | 0 | 0 | 0 | 0 | 0 | 0 / 0 |"
            )
            continue
        imgs = ds["images"]
        lbls = ds["labels"]
        hlth = ds["image_health"]
        lines.append(
            f"| `{name}` | PRESENT | {imgs['total']:,} | "
            f"{imgs['rf_augmented_count']:,} | {imgs['unique_canonical_stems']:,} | "
            f"{lbls['total_label_files']:,} | {lbls['bbox_lines']:,} | "
            f"{lbls['polygon_lines']:,} | {hlth['corrupt_images']} / {hlth['checked_images']} |"
        )

    for name, ds in report["datasets"].items():
        lines.extend(["", f"## `{name}`", ""])
        if ds["status"] != "PRESENT":
            lines.append(f"- **Status:** `MISSING` (`{ds['path']}`)")
            continue

        imgs = ds["images"]
        lbls = ds["labels"]
        hlth = ds["image_health"]
        meta = ds["metadata"]

        lines.append("### Directory Tree (depth <= 3)")
        lines.append("```text")
        for node in ds["tree_summary"][:40]:
            indent = "  " * node["depth"]
            ext_str = ", ".join(
                f"{ext}:{cnt}" for ext, cnt in list(node["direct_extensions"].items())[:5]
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

        lines.append("### Metadata")
        if meta["yaml_files"]:
            for ypath, yinfo in meta["yaml_files"].items():
                lines.append(
                    f"- YAML `{ypath}`: `nc={yinfo['nc']}`, `names={yinfo['names']}`"
                )
        else:
            lines.append("- YAML: none")

        if meta["json_files"]:
            for jpath, jinfo in meta["json_files"].items():
                if jinfo.get("is_coco"):
                    cat_names = [c.get("name") for c in jinfo.get("categories", [])]
                    lines.append(
                        f"- COCO JSON `{jpath}`: images={jinfo['images_count']}, "
                        f"annotations={jinfo['annotations_count']}, "
                        f"categories={jinfo['categories_count']} {cat_names[:15]}"
                    )
                elif "error" in jinfo:
                    lines.append(f"- JSON `{jpath}`: ERROR `{jinfo['error']}`")
                else:
                    lines.append(
                        f"- JSON `{jpath}`: non-COCO (`{jinfo.get('json_type')}`)"
                    )
        else:
            lines.append("- JSON: none")

        lines.append("### Images & Labels")
        lines.append(
            f"- **Images:** {imgs['total']:,} | **Ext:** `{imgs['by_extension']}` | "
            f"**`.rf.<hex>`:** {imgs['rf_augmented_count']:,} | "
            f"**Unique canonical stems:** {imgs['unique_canonical_stems']:,}"
        )
        lines.append(f"- **Sample images:** `{imgs['sample_filenames'][:5]}`")
        lines.append(
            f"- **Labels:** files={lbls['total_label_files']:,}, "
            f"empty={lbls['empty_label_files']:,}, "
            f"missing={lbls['missing_labels']:,}, "
            f"orphan={lbls['orphan_labels']:,}"
        )
        lines.append(
            f"- **Annotations:** bbox={lbls['bbox_lines']:,}, "
            f"polygon={lbls['polygon_lines']:,}, "
            f"malformed={lbls['malformed_lines']:,}, "
            f"oob_boxes={lbls['oob_boxes']:,}, "
            f"oob_polygons={lbls['oob_polygons']:,}"
        )
        if lbls["class_counts"]:
            lines.append(f"- **Class ID counts:** `{lbls['class_counts']}`")

        lines.append("### Image Health")
        lines.append(
            f"- **Checked:** {hlth['checked_images']:,} / {hlth['total_images']:,} "
            f"({hlth['mode']}) | **Corrupt:** {hlth['corrupt_images']}"
        )
        lines.append(
            f"- **Resolution buckets:** `{hlth['resolution_buckets']}` | "
            f"**W range:** `{hlth['width_range']}` | **H range:** `{hlth['height_range']}`"
        )

        if "plitterstreet_check" in ds:
            pc = ds["plitterstreet_check"]
            lines.append("### Plitterstreet Split & Extracted Match Check")
            lines.append(
                f"- **annotations.zip:** {pc['annotations_zip_present']} | "
                f"**annotations_extracted/:** {pc['annotations_extracted_present']} | "
                f"**extracted/:** {pc['extracted_dir_present']}"
            )
            lines.append(
                f"- **Target JSON source:** `{pc['target_json_source']}` | "
                f"**Load error:** `{pc['load_error']}`"
            )
            if "json_image_entries" in pc:
                lines.append(
                    f"- **JSON image entries:** {pc['json_image_entries']:,} | "
                    f"**Extracted images on disk:** {pc['extracted_image_files_count']:,} | "
                    f"**Total disk images:** {pc['total_disk_image_files_count']:,}"
                )
                lines.append(
                    f"- **Matches in `extracted/`:** rel={pc['matched_rel_path_in_extracted']:,}, "
                    f"basename={pc['matched_basename_in_extracted']:,}"
                )
                lines.append(
                    f"- **Matches anywhere in `plitterstreet/`:** "
                    f"rel={pc['matched_rel_path_anywhere']:,}, "
                    f"basename={pc['matched_basename_anywhere']:,}"
                )

    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Audit candidate raw litter/waste datasets (v2)."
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
