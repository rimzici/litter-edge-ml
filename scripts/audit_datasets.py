"""Dataset audit CLI for raw datasets in `data/raw_datasets`.

Scans the four raw datasets (`Domestic Trash.v1i.yolo26`, `archive`,
`plitterstreet`, and `Urban Civic Issues Image Dataset Potholes and Garb`),
writes a structured JSON report, and prints (and optionally saves) a clean
Markdown summary report.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
from typing import Any
import xml.etree.ElementTree as ET
import zipfile

from PIL import Image

DEFAULT_RAW_DIR = Path("/Volumes/T7/hobbies/litter-edge-ml/data/raw_datasets")
DEFAULT_JSON_OUT = Path("/Volumes/T7/hobbies/litter-edge-ml/docs/dataset_audit_v1.json")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}

DOMESTIC_ID_RE = re.compile(r"Datacluster-Trash-(\d+)")
ARCHIVE_ID_RE = re.compile(r"Datacluster Trash \((\d+)\)")


def is_visible_file(path: Path) -> bool:
    """Return True if path is a regular non-hidden file."""
    return path.is_file() and not path.name.startswith(".")


def compute_md5(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute hex MD5 digest of a file using streaming reads."""
    digest = hashlib.md5()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def verify_image(path: Path) -> tuple[bool, str | None]:
    """Verify image integrity via PIL.Image.verify(), always closing handles."""
    try:
        with Image.open(path) as img:
            img.verify()
        return True, None
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {exc}"


def parse_data_yaml_names(yaml_path: Path) -> dict[str, Any]:
    """Parse `nc` and `names` from a YOLO data.yaml using stdlib only."""
    result: dict[str, Any] = {"present": yaml_path.is_file(), "nc": None, "names": {}}
    if not yaml_path.is_file():
        return result

    text = yaml_path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()

    names_list: list[str] = []
    in_names_block = False
    for raw_line in lines:
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue

        nc_match = re.match(r"^nc\s*:\s*(\d+)\s*$", stripped)
        if nc_match:
            result["nc"] = int(nc_match.group(1))
            in_names_block = False
            continue

        inline_names = re.match(r"^names\s*:\s*\[(.*)\]\s*$", stripped)
        if inline_names:
            inner = inline_names.group(1).strip()
            if inner:
                for item in inner.split(","):
                    cleaned = item.strip().strip("'\"")
                    if cleaned:
                        names_list.append(cleaned)
            in_names_block = False
            continue

        if re.match(r"^names\s*:\s*$", stripped):
            in_names_block = True
            continue

        if in_names_block:
            item_match = re.match(r"^-\s*(.+)$", stripped)
            if item_match:
                names_list.append(item_match.group(1).strip().strip("'\""))
            elif ":" in stripped:
                dict_match = re.match(r"^(\d+)\s*:\s*(.+)$", stripped)
                if dict_match:
                    idx = int(dict_match.group(1))
                    result["names"][str(idx)] = dict_match.group(2).strip().strip("'\"")
                else:
                    in_names_block = False

    if names_list and not result["names"]:
        result["names"] = {str(idx): name for idx, name in enumerate(names_list)}

    return result


def validate_yolo_label_file(label_path: Path) -> dict[str, Any]:
    """Validate a single YOLO `.txt` label file for format and box bounds."""
    text = label_path.read_text(encoding="utf-8", errors="replace")
    non_empty_lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not non_empty_lines:
        return {
            "is_empty": True,
            "total_lines": 0,
            "valid_boxes": 0,
            "malformed_lines": 0,
            "oob_boxes": 0,
            "class_counts": Counter(),
            "errors": [],
        }

    valid_boxes = 0
    malformed_lines = 0
    oob_boxes = 0
    class_counts: Counter[int] = Counter()
    errors: list[str] = []

    for line_no, line in enumerate(non_empty_lines, start=1):
        tokens = line.split()
        if len(tokens) != 5:
            malformed_lines += 1
            errors.append(f"L{line_no}: expected 5 tokens, got {len(tokens)}")
            continue
        try:
            cls_id = int(tokens[0])
            cx, cy, w, h = (float(tok) for tok in tokens[1:5])
        except ValueError:
            malformed_lines += 1
            errors.append(f"L{line_no}: non-numeric token")
            continue

        if cls_id < 0 or not all(math.isfinite(v) for v in (cx, cy, w, h)):
            malformed_lines += 1
            errors.append(f"L{line_no}: negative class or non-finite coords")
            continue

        class_counts[cls_id] += 1
        in_bounds = (
            0.0 <= cx <= 1.0
            and 0.0 <= cy <= 1.0
            and 0.0 < w <= 1.0
            and 0.0 < h <= 1.0
        )
        if not in_bounds:
            oob_boxes += 1
            errors.append(f"L{line_no}: OOB box ({cx}, {cy}, {w}, {h})")
        else:
            valid_boxes += 1

    return {
        "is_empty": False,
        "total_lines": len(non_empty_lines),
        "valid_boxes": valid_boxes,
        "malformed_lines": malformed_lines,
        "oob_boxes": oob_boxes,
        "class_counts": class_counts,
        "errors": errors,
    }


def summarize_md5_duplicates(md5_to_paths: dict[str, list[str]], total_files: int) -> dict[str, Any]:
    """Summarize exact MD5 uniqueness and duplicate counts."""
    unique_md5s = len(md5_to_paths)
    dup_groups = {h: paths for h, paths in md5_to_paths.items() if len(paths) > 1}
    duplicate_extra_files = sum(len(paths) - 1 for paths in dup_groups.values())
    sample_groups = [
        {"md5": h, "count": len(paths), "files": paths[:5]}
        for h, paths in list(dup_groups.items())[:10]
    ]
    return {
        "total_hashed_files": total_files,
        "unique_md5s": unique_md5s,
        "duplicate_md5_groups": len(dup_groups),
        "duplicate_extra_files": duplicate_extra_files,
        "sample_duplicate_groups": sample_groups,
    }


def audit_domestic_trash(dataset_dir: Path) -> tuple[dict[str, Any], set[str], set[str]]:
    """Audit `Domestic Trash.v1i.yolo26` across train/valid/test splits."""
    if not dataset_dir.is_dir():
        return {"present": False, "path": str(dataset_dir)}, set(), set()

    yaml_info = parse_data_yaml_names(dataset_dir / "data.yaml")
    splits_out: dict[str, Any] = {}
    total_class_counts: Counter[int] = Counter()
    md5_to_paths: dict[str, list[str]] = defaultdict(list)
    id_to_paths: dict[str, list[str]] = defaultdict(list)

    totals = Counter()
    all_corrupt: list[dict[str, str]] = []
    all_box_errors: list[dict[str, Any]] = []

    for split in ("train", "valid", "test"):
        split_dir = dataset_dir / split
        img_dir = split_dir / "images"
        lbl_dir = split_dir / "labels"
        if not split_dir.is_dir():
            splits_out[split] = {"present": False}
            continue

        img_files = (
            sorted(
                p
                for p in img_dir.iterdir()
                if is_visible_file(p) and p.suffix.lower() in IMAGE_EXTENSIONS
            )
            if img_dir.is_dir()
            else []
        )
        lbl_files = (
            sorted(
                p
                for p in lbl_dir.iterdir()
                if is_visible_file(p) and p.suffix.lower() == ".txt"
            )
            if lbl_dir.is_dir()
            else []
        )

        img_stems = {p.stem: p for p in img_files}
        lbl_stems = {p.stem: p for p in lbl_files}
        missing_labels = sorted(set(img_stems) - set(lbl_stems))
        orphan_labels = sorted(set(lbl_stems) - set(img_stems))

        split_corrupt = 0
        for img_path in img_files:
            rel = f"{split}/images/{img_path.name}"
            ok, err = verify_image(img_path)
            if not ok:
                split_corrupt += 1
                if len(all_corrupt) < 50:
                    all_corrupt.append({"file": rel, "error": err or "unknown"})
            md5_to_paths[compute_md5(img_path)].append(rel)

            id_match = DOMESTIC_ID_RE.search(img_path.name)
            if id_match:
                id_to_paths[id_match.group(1)].append(rel)

        split_empty_labels = 0
        split_valid_boxes = 0
        split_malformed_lines = 0
        split_oob_boxes = 0
        split_classes: Counter[int] = Counter()

        for lbl_path in lbl_files:
            res = validate_yolo_label_file(lbl_path)
            if res["is_empty"]:
                split_empty_labels += 1
            split_valid_boxes += res["valid_boxes"]
            split_malformed_lines += res["malformed_lines"]
            split_oob_boxes += res["oob_boxes"]
            split_classes.update(res["class_counts"])
            if res["errors"] and len(all_box_errors) < 50:
                all_box_errors.append(
                    {
                        "file": f"{split}/labels/{lbl_path.name}",
                        "errors": res["errors"][:5],
                    }
                )

        total_class_counts.update(split_classes)
        totals["images"] += len(img_files)
        totals["labels"] += len(lbl_files)
        totals["missing_labels"] += len(missing_labels)
        totals["orphan_labels"] += len(orphan_labels)
        totals["empty_labels"] += split_empty_labels
        totals["corrupt_images"] += split_corrupt
        totals["valid_boxes"] += split_valid_boxes
        totals["malformed_lines"] += split_malformed_lines
        totals["oob_boxes"] += split_oob_boxes

        splits_out[split] = {
            "present": True,
            "images": len(img_files),
            "labels": len(lbl_files),
            "missing_labels": len(missing_labels),
            "orphan_labels": len(orphan_labels),
            "empty_labels": split_empty_labels,
            "corrupt_images": split_corrupt,
            "valid_boxes": split_valid_boxes,
            "malformed_lines": split_malformed_lines,
            "oob_boxes": split_oob_boxes,
            "class_counts": {str(k): v for k, v in sorted(split_classes.items())},
        }

    named_class_counts = {
        f"{cls_id} ({yaml_info['names'].get(str(cls_id), 'unknown')})": count
        for cls_id, count in sorted(total_class_counts.items())
    }
    dup_id_groups = {k: v for k, v in id_to_paths.items() if len(v) > 1}

    report = {
        "present": True,
        "path": str(dataset_dir),
        "format": "yolo_txt",
        "data_yaml": yaml_info,
        "splits": splits_out,
        "totals": dict(totals),
        "class_counts_by_id": {str(k): v for k, v in sorted(total_class_counts.items())},
        "class_counts_named": named_class_counts,
        "md5_duplicates": summarize_md5_duplicates(md5_to_paths, totals["images"]),
        "datacluster_ids": {
            "matched_images": sum(len(v) for v in id_to_paths.values()),
            "unique_ids": len(id_to_paths),
            "duplicate_id_groups": len(dup_id_groups),
            "duplicate_extra_files": sum(len(v) - 1 for v in dup_id_groups.values()),
        },
        "corrupt_image_samples": all_corrupt,
        "box_error_samples": all_box_errors,
    }
    return report, set(md5_to_paths.keys()), set(id_to_paths.keys())


def audit_archive(dataset_dir: Path) -> tuple[dict[str, Any], set[str], set[str]]:
    """Audit `archive` Pascal VOC XML annotations and JPEGs."""
    if not dataset_dir.is_dir():
        return {"present": False, "path": str(dataset_dir)}, set(), set()

    img_dir = dataset_dir / "trash" / "trash"
    xml_dir = dataset_dir / "annotation" / "trash annotated"

    img_files = (
        sorted(
            p
            for p in img_dir.iterdir()
            if is_visible_file(p) and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if img_dir.is_dir()
        else []
    )
    xml_files = (
        sorted(
            p
            for p in xml_dir.iterdir()
            if is_visible_file(p) and p.suffix.lower() == ".xml"
        )
        if xml_dir.is_dir()
        else []
    )

    img_stems = {p.stem for p in img_files}
    xml_stems = {p.stem for p in xml_files}

    corrupt_images: list[dict[str, str]] = []
    md5_to_paths: dict[str, list[str]] = defaultdict(list)
    id_to_paths: dict[str, list[str]] = defaultdict(list)

    for img_path in img_files:
        ok, err = verify_image(img_path)
        if not ok and len(corrupt_images) < 50:
            corrupt_images.append({"file": img_path.name, "error": err or "unknown"})
        md5_to_paths[compute_md5(img_path)].append(img_path.name)

        id_match = ARCHIVE_ID_RE.search(img_path.name)
        if id_match:
            id_to_paths[id_match.group(1)].append(img_path.name)

    xml_errors: list[dict[str, str]] = []
    object_classes: Counter[str] = Counter()
    xmls_with_zero_objects = 0
    total_objects = 0

    for xml_path in xml_files:
        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()
        except Exception as exc:  # noqa: BLE001
            if len(xml_errors) < 50:
                xml_errors.append({"file": xml_path.name, "error": f"{type(exc).__name__}: {exc}"})
            continue

        objs = root.findall("object")
        if not objs:
            xmls_with_zero_objects += 1
        for obj in objs:
            name_el = obj.find("name")
            cls_name = name_el.text.strip() if (name_el is not None and name_el.text) else "<missing>"
            object_classes[cls_name] += 1
            total_objects += 1

    dup_id_groups = {k: v for k, v in id_to_paths.items() if len(v) > 1}

    report = {
        "present": True,
        "path": str(dataset_dir),
        "format": "pascal_voc_xml",
        "images_dir_exists": img_dir.is_dir(),
        "annotations_dir_exists": xml_dir.is_dir(),
        "images": len(img_files),
        "xmls": len(xml_files),
        "images_missing_xml": len(img_stems - xml_stems),
        "xmls_missing_image": len(xml_stems - img_stems),
        "corrupt_images": len(corrupt_images),
        "corrupt_image_samples": corrupt_images,
        "xml_parse_errors": len(xml_errors),
        "xml_parse_error_samples": xml_errors,
        "total_objects": total_objects,
        "xmls_with_zero_objects": xmls_with_zero_objects,
        "object_class_counts": dict(object_classes.most_common()),
        "md5_duplicates": summarize_md5_duplicates(md5_to_paths, len(img_files)),
        "datacluster_ids": {
            "matched_images": sum(len(v) for v in id_to_paths.values()),
            "unique_ids": len(id_to_paths),
            "duplicate_id_groups": len(dup_id_groups),
            "duplicate_extra_files": sum(len(v) - 1 for v in dup_id_groups.values()),
        },
    }
    return report, set(md5_to_paths.keys()), set(id_to_paths.keys())


def compute_cross_dataset_overlap(
    domestic_md5s: set[str],
    domestic_ids: set[str],
    archive_md5s: set[str],
    archive_ids: set[str],
) -> dict[str, Any]:
    """Compute ID and exact MD5 overlap between Domestic Trash and archive."""
    shared_ids = sorted(domestic_ids & archive_ids, key=lambda x: int(x) if x.isdigit() else x)
    shared_md5s = sorted(domestic_md5s & archive_md5s)
    return {
        "datasets": ["Domestic Trash.v1i.yolo26", "archive"],
        "domestic_unique_ids": len(domestic_ids),
        "archive_unique_ids": len(archive_ids),
        "shared_datacluster_id_count": len(shared_ids),
        "shared_id_pct_of_domestic": round(100.0 * len(shared_ids) / len(domestic_ids), 2)
        if domestic_ids
        else 0.0,
        "shared_id_pct_of_archive": round(100.0 * len(shared_ids) / len(archive_ids), 2)
        if archive_ids
        else 0.0,
        "shared_id_samples": shared_ids[:20],
        "exact_md5_overlap_count": len(shared_md5s),
        "note": (
            "Roboflow re-encoding alters JPEG bytes/metadata/dimensions, so exact MD5 "
            "overlap can be 0 even when Datacluster numeric IDs overlap heavily."
        ),
    }


def audit_plitterstreet(dataset_dir: Path) -> dict[str, Any]:
    """Audit `plitterstreet` disk images and `*.zip` (COCO JSON splits)."""
    if not dataset_dir.is_dir():
        return {"present": False, "path": str(dataset_dir)}

    images_on_disk = [
        p
        for p in dataset_dir.rglob("*")
        if is_visible_file(p) and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    zip_paths = sorted(p for p in dataset_dir.glob("*.zip") if is_visible_file(p))

    zips_report: dict[str, Any] = {}
    for zp in zip_paths:
        try:
            with zipfile.ZipFile(zp, "r") as zf:
                infos = zf.infolist()
                file_entries = [i for i in infos if not i.is_dir()]
                dir_entries = [i for i in infos if i.is_dir()]
                coco_splits: dict[str, Any] = {}

                for info in file_entries:
                    if not info.filename.lower().endswith(".json"):
                        continue
                    try:
                        payload = json.loads(zf.read(info.filename).decode("utf-8", errors="replace"))
                        images = payload.get("images", []) if isinstance(payload, dict) else []
                        annotations = payload.get("annotations", []) if isinstance(payload, dict) else []
                        categories = payload.get("categories", []) if isinstance(payload, dict) else []
                        coco_splits[info.filename] = {
                            "images": len(images) if isinstance(images, list) else 0,
                            "annotations": len(annotations) if isinstance(annotations, list) else 0,
                            "categories": len(categories) if isinstance(categories, list) else 0,
                            "category_names": [
                                c.get("name") for c in categories if isinstance(c, dict) and "name" in c
                            ]
                            if isinstance(categories, list)
                            else [],
                        }
                    except Exception as exc:  # noqa: BLE001
                        coco_splits[info.filename] = {"error": f"{type(exc).__name__}: {exc}"}

                zips_report[zp.name] = {
                    "total_entries": len(infos),
                    "file_entries": len(file_entries),
                    "dir_entries": len(dir_entries),
                    "coco_json_splits": coco_splits,
                }
        except Exception as exc:  # noqa: BLE001
            zips_report[zp.name] = {"error": f"{type(exc).__name__}: {exc}"}

    return {
        "present": True,
        "path": str(dataset_dir),
        "format": "coco_json_zip",
        "image_files_on_disk": len(images_on_disk),
        "zip_files_found": [p.name for p in zip_paths],
        "zips": zips_report,
    }


def audit_urban_civic(dataset_dir: Path) -> dict[str, Any]:
    """Audit classification-only folders in `Urban Civic Issues Image Dataset Potholes and Garb`."""
    if not dataset_dir.is_dir():
        return {"present": False, "path": str(dataset_dir)}

    subfolders = ["garbage/no", "garbage/yes", "pothole/no", "pothole/yes"]
    folders_report: dict[str, Any] = {}
    folder_md5_sets: dict[str, set[str]] = {}
    all_image_md5s: dict[str, list[str]] = defaultdict(list)

    total_images = 0
    total_mp4 = 0
    total_corrupt = 0

    for rel_folder in subfolders:
        folder_path = dataset_dir / rel_folder
        if not folder_path.is_dir():
            folders_report[rel_folder] = {"present": False}
            folder_md5_sets[rel_folder] = set()
            continue

        ext_counts: Counter[str] = Counter()
        img_ext_counts: Counter[str] = Counter()
        mp4_count = 0
        other_count = 0
        corrupt_samples: list[dict[str, str]] = []
        md5_to_files: dict[str, list[str]] = defaultdict(list)
        folder_img_count = 0

        for path in sorted(p for p in folder_path.rglob("*") if is_visible_file(p)):
            ext = path.suffix.lower() or "<none>"
            ext_counts[ext] += 1
            if ext in IMAGE_EXTENSIONS:
                folder_img_count += 1
                img_ext_counts[ext] += 1
                ok, err = verify_image(path)
                if not ok and len(corrupt_samples) < 50:
                    corrupt_samples.append({"file": path.name, "error": err or "unknown"})
                digest = compute_md5(path)
                md5_to_files[digest].append(path.name)
                all_image_md5s[digest].append(f"{rel_folder}/{path.name}")
            elif ext == ".mp4":
                mp4_count += 1
            else:
                other_count += 1

        total_images += folder_img_count
        total_mp4 += mp4_count
        total_corrupt += len(corrupt_samples)
        folder_md5_sets[rel_folder] = set(md5_to_files.keys())

        folders_report[rel_folder] = {
            "present": True,
            "images": folder_img_count,
            "images_by_ext": dict(sorted(img_ext_counts.items())),
            "mp4_videos": mp4_count,
            "other_files": other_count,
            "all_extensions": dict(sorted(ext_counts.items())),
            "corrupt_images": len(corrupt_samples),
            "corrupt_image_samples": corrupt_samples,
            "md5_duplicates": summarize_md5_duplicates(md5_to_files, folder_img_count),
        }

    pairwise_overlaps: dict[str, int] = {}
    for f1, f2 in itertools.combinations(subfolders, 2):
        pairwise_overlaps[f"{f1} <-> {f2}"] = len(folder_md5_sets[f1] & folder_md5_sets[f2])

    return {
        "present": True,
        "path": str(dataset_dir),
        "format": "classification_folders",
        "totals": {
            "images": total_images,
            "mp4_videos": total_mp4,
            "corrupt_images": total_corrupt,
            "unique_image_md5s": len(all_image_md5s),
        },
        "folders": folders_report,
        "global_md5_duplicates": summarize_md5_duplicates(all_image_md5s, total_images),
        "pairwise_md5_overlaps": pairwise_overlaps,
    }


def format_markdown_report(report: dict[str, Any]) -> str:
    """Format the dataset audit dictionary as a clean Markdown summary."""
    ds = report["datasets"]
    dom = ds.get("Domestic Trash.v1i.yolo26", {})
    arc = ds.get("archive", {})
    plit = ds.get("plitterstreet", {})
    urb = ds.get("Urban Civic Issues Image Dataset Potholes and Garb", {})
    ov = report.get("cross_dataset_overlap", {})

    lines: list[str] = [
        "# Raw Dataset Audit Summary",
        "",
        f"- **Raw directory:** `{report['raw_dir']}`",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        "",
        "## Overview",
        "",
        "| Dataset | Format | Images | Labels / Annotations | Corrupt Images | Unique MD5s | Notes |",
        "|---|---|---:|---:|---:|---:|---|",
    ]

    if dom.get("present"):
        t = dom["totals"]
        lines.append(
            f"| Domestic Trash.v1i.yolo26 | YOLO `.txt` | {t['images']} | "
            f"{t['labels']} files ({t['valid_boxes']} valid, {t['oob_boxes']} OOB, {t['malformed_lines']} malformed) | "
            f"{t['corrupt_images']} | {dom['md5_duplicates']['unique_md5s']} | "
            f"missing_lbl={t['missing_labels']}, empty_lbl={t['empty_labels']}, "
            f"unique_ids={dom['datacluster_ids']['unique_ids']} |"
        )
    else:
        lines.append("| Domestic Trash.v1i.yolo26 | YOLO `.txt` | 0 | 0 | 0 | 0 | missing |")

    if arc.get("present"):
        lines.append(
            f"| archive | Pascal VOC `.xml` | {arc['images']} | "
            f"{arc['xmls']} xmls ({arc['total_objects']} objs, {arc['xml_parse_errors']} err) | "
            f"{arc['corrupt_images']} | {arc['md5_duplicates']['unique_md5s']} | "
            f"unique_ids={arc['datacluster_ids']['unique_ids']} |"
        )
    else:
        lines.append("| archive | Pascal VOC `.xml` | 0 | 0 | 0 | 0 | missing |")

    if plit.get("present"):
        zips = plit.get("zips", {})
        ann_zip = zips.get("annotations.zip", {})
        coco_count = len(ann_zip.get("coco_json_splits", {})) if isinstance(ann_zip, dict) else 0
        lines.append(
            f"| plitterstreet | COCO JSON (`.zip`) | {plit['image_files_on_disk']} on disk | "
            f"{coco_count} JSONs in `annotations.zip` | 0 | 0 | "
            f"zips={len(plit.get('zip_files_found', []))} |"
        )
    else:
        lines.append("| plitterstreet | COCO JSON (`.zip`) | 0 | 0 | 0 | 0 | missing |")

    if urb.get("present"):
        ut = urb["totals"]
        lines.append(
            f"| Urban Civic Issues ... | Classification folders | {ut['images']} | "
            f"0 (classification only) | {ut['corrupt_images']} | {ut['unique_image_md5s']} | "
            f"mp4_videos={ut['mp4_videos']} |"
        )
    else:
        lines.append("| Urban Civic Issues ... | Classification folders | 0 | 0 | 0 | 0 | missing |")

    if dom.get("present"):
        lines.extend(
            [
                "",
                "## Domestic Trash.v1i.yolo26 Splits & Classes",
                "",
                "| Split | Images | Labels | Missing Lbl | Empty Lbl | Corrupt | Valid Boxes | Malformed | OOB |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for split in ("train", "valid", "test"):
            sp = dom["splits"].get(split, {})
            if sp.get("present"):
                lines.append(
                    f"| {split} | {sp['images']} | {sp['labels']} | {sp['missing_labels']} | "
                    f"{sp['empty_labels']} | {sp['corrupt_images']} | {sp['valid_boxes']} | "
                    f"{sp['malformed_lines']} | {sp['oob_boxes']} |"
                )
        lines.append("")
        lines.append(f"- **Class counts:** `{dom['class_counts_named']}`")

    if arc.get("present"):
        lines.extend(
            [
                "",
                "## Archive & Cross-Dataset Overlap",
                "",
                f"- **Archive object classes:** `{arc['object_class_counts']}`",
                f"- **Datacluster ID overlap (Domestic Trash vs archive):** "
                f"`{ov.get('shared_datacluster_id_count', 0)}` shared IDs "
                f"({ov.get('shared_id_pct_of_domestic', 0.0)}% of Domestic Trash, "
                f"{ov.get('shared_id_pct_of_archive', 0.0)}% of archive)",
                f"- **Exact MD5 overlap (Domestic Trash vs archive):** "
                f"`{ov.get('exact_md5_overlap_count', 0)}` ({ov.get('note', '')})",
            ]
        )

    if plit.get("present") and plit.get("zips"):
        lines.extend(
            [
                "",
                "## plitterstreet Zip Contents",
                "",
                "| Zip / JSON Entry | Images | Annotations | Categories |",
                "|---|---:|---:|---:|",
            ]
        )
        for zname, zdata in plit["zips"].items():
            for jname, jdata in zdata.get("coco_json_splits", {}).items():
                if "error" in jdata:
                    lines.append(f"| `{zname}:{jname}` | err | err | {jdata['error']} |")
                else:
                    lines.append(
                        f"| `{zname}:{jname}` | {jdata['images']} | {jdata['annotations']} | {jdata['categories']} |"
                    )

    if urb.get("present"):
        lines.extend(
            [
                "",
                "## Urban Civic Issues Folders & Pairwise MD5 Overlaps",
                "",
                "| Folder | Images | Extensions | `.mp4` | Corrupt | Unique MD5s |",
                "|---|---:|---|---:|---:|---:|",
            ]
        )
        for fname, fdata in urb["folders"].items():
            if fdata.get("present"):
                lines.append(
                    f"| `{fname}` | {fdata['images']} | `{fdata['images_by_ext']}` | "
                    f"{fdata['mp4_videos']} | {fdata['corrupt_images']} | "
                    f"{fdata['md5_duplicates']['unique_md5s']} |"
                )
        lines.extend(
            [
                "",
                "| Folder Pair | Exact MD5 Overlap |",
                "|---|---:|",
            ]
        )
        for pair, count in urb["pairwise_md5_overlaps"].items():
            lines.append(f"| `{pair}` | {count} |")

    lines.append("")
    return "\n".join(lines)


def run_audit(raw_dir: Path) -> dict[str, Any]:
    """Run all dataset audits under `raw_dir` and return full JSON-serializable report."""
    dom_report, dom_md5s, dom_ids = audit_domestic_trash(raw_dir / "Domestic Trash.v1i.yolo26")
    arc_report, arc_md5s, arc_ids = audit_archive(raw_dir / "archive")
    plit_report = audit_plitterstreet(raw_dir / "plitterstreet")
    urban_report = audit_urban_civic(
        raw_dir / "Urban Civic Issues Image Dataset Potholes and Garb"
    )

    overlap_report = compute_cross_dataset_overlap(
        domestic_md5s=dom_md5s,
        domestic_ids=dom_ids,
        archive_md5s=arc_md5s,
        archive_ids=arc_ids,
    )

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_dir": str(raw_dir),
        "datasets": {
            "Domestic Trash.v1i.yolo26": dom_report,
            "archive": arc_report,
            "plitterstreet": plit_report,
            "Urban Civic Issues Image Dataset Potholes and Garb": urban_report,
        },
        "cross_dataset_overlap": overlap_report,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Audit raw datasets in litter-edge-ml.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help=f"Root directory of raw datasets (default: {DEFAULT_RAW_DIR})",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=DEFAULT_JSON_OUT,
        help=f"Output JSON report path (default: {DEFAULT_JSON_OUT})",
    )
    parser.add_argument(
        "--md-out",
        type=Path,
        default=None,
        help="Optional output path to save the Markdown audit summary.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = parse_args(argv)
    report = run_audit(args.raw_dir)

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_text = format_markdown_report(report)
    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md_text, encoding="utf-8")

    print(md_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
