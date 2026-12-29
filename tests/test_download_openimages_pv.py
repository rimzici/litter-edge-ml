"""Unit tests for scripts/download_openimages_pv.py."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.download_openimages_pv import (
    greedy_nms_xyxy,
    is_permissive_license,
    load_class_map,
    load_permissive_image_meta,
    select_openimages_records,
)


def test_is_permissive_license_strict_filtering() -> None:
    assert is_permissive_license("https://creativecommons.org/licenses/by/2.0/") is True
    assert is_permissive_license("http://creativecommons.org/licenses/by/4.0/") is True
    assert is_permissive_license("https://creativecommons.org/publicdomain/mark/1.0/") is True
    assert is_permissive_license("https://creativecommons.org/choose/zero/") is True

    # Must reject NC, SA, ND, empty, and unknown URLs
    assert is_permissive_license("https://creativecommons.org/licenses/by-nc/2.0/") is False
    assert is_permissive_license("https://creativecommons.org/licenses/by-sa/2.0/") is False
    assert is_permissive_license("https://creativecommons.org/licenses/by-nd/2.0/") is False
    assert is_permissive_license("https://creativecommons.org/licenses/by-nc-sa/2.0/") is False
    assert is_permissive_license("") is False
    assert is_permissive_license("https://example.com/custom") is False


def test_greedy_nms_deduplicates_nested_vehicle_boxes() -> None:
    boxes = [
        (1, 0.1, 0.1, 0.5, 0.5),
        (1, 0.11, 0.11, 0.49, 0.49),  # high IoU duplicate (e.g. Car + Taxi)
        (0, 0.1, 0.1, 0.5, 0.5),      # different class -> kept
    ]
    kept = greedy_nms_xyxy(boxes, iou_thresh=0.65)
    assert len(kept) == 2
    assert {k[0] for k in kept} == {0, 1}


def test_select_openimages_records_filters_litter_group_and_licenses(tmp_path: Path) -> None:
    cls_csv = tmp_path / "cls.csv"
    cls_csv.write_text(
        "/m/person,Person\n"
        "/m/car,Car\n"
        "/m/taxi,Taxi\n"
        "/m/bottle,Bottle\n",
        encoding="utf-8",
    )
    imgs_csv = tmp_path / "imgs.csv"
    imgs_csv.write_text(
        "ImageID,License,OriginalURL,Author,Rotation\n"
        "img_veh,https://creativecommons.org/licenses/by/2.0/,u1,a1,0\n"
        "img_per,https://creativecommons.org/licenses/by/2.0/,u2,a2,0\n"
        "img_bg,https://creativecommons.org/publicdomain/mark/1.0/,u3,a3,0\n"
        "img_lit,https://creativecommons.org/licenses/by/2.0/,u4,a4,0\n"
        "img_nc,https://creativecommons.org/licenses/by-nc/2.0/,u5,a5,0\n",
        encoding="utf-8",
    )
    ann_csv = tmp_path / "ann.csv"
    ann_csv.write_text(
        "ImageID,Source,LabelName,Confidence,XMin,XMax,YMin,YMax,IsOccluded,IsTruncated,IsGroupOf,IsDepiction,IsInside\n"
        "img_veh,x,/m/car,1,0.1,0.5,0.2,0.6,0,0,0,0,0\n"
        "img_veh,x,/m/taxi,1,0.11,0.49,0.21,0.59,0,0,0,0,0\n"  # dup of car -> NMS removes
        "img_veh,x,/m/person,1,0.6,0.7,0.2,0.8,0,0,1,0,0\n"     # group -> skipped
        "img_per,x,/m/person,1,0.2,0.4,0.1,0.9,0,0,0,0,0\n"
        "img_lit,x,/m/car,1,0.1,0.5,0.2,0.6,0,0,0,0,0\n"
        "img_lit,x,/m/bottle,1,0.7,0.8,0.7,0.9,0,0,0,0,0\n"     # excluded due to bottle
        "img_nc,x,/m/car,1,0.1,0.5,0.2,0.6,0,0,0,0,0\n",        # excluded due to NC license
        encoding="utf-8",
    )

    class_map = load_class_map(cls_csv)
    allowed = load_permissive_image_meta(imgs_csv)
    assert set(allowed.keys()) == {"img_veh", "img_per", "img_bg", "img_lit"}

    records, stats = select_openimages_records(
        allowed_images=allowed,
        class_map=class_map,
        annotations_csv=ann_csv,
        max_images=10,
        target_vehicle=5,
        target_person=5,
        target_bg=5,
        seed=42,
    )
    ids = {r["image_id"] for r in records}
    assert ids == {"img_veh", "img_per", "img_bg"}
    veh_rec = next(r for r in records if r["image_id"] == "img_veh")
    assert len(veh_rec["boxes_yolo"]) == 1  # Car+Taxi deduped, group Person dropped
    assert veh_rec["boxes_yolo"][0][0] == 1
    assert stats["excluded_litter_contaminated"] == 1
    assert stats["selected_boxes"] == {"person": 1, "vehicle": 1}
