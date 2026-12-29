"""Unit tests for scripts/build_dataset_v6.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.build_dataset_v2 import V2Record
from scripts.build_dataset_v6 import (
    ALLOWLISTED_V6_SOURCES,
    RFDETR_COCO_PERSON_IDS,
    RFDETR_COCO_VEHICLE_IDS,
    assert_all_sources_allowlisted,
    load_coco_val2017_permissive,
    load_openimages_ccby,
    main as build_v6_main,
)


def test_allowlist_guard_blocks_restricted_sources() -> None:
    good = [
        V2Record(
            record_id="r1",
            source=s,
            image_path="/tmp/a.jpg",
            boxes=[],
            width=100,
            height=100,
            sha256="a",
            dhash=0,
            base_stem="a",
        )
        for s in ALLOWLISTED_V6_SOURCES
    ]
    assert_all_sources_allowlisted(good)

    for bad_src in ("visdrone_det", "exdark_hf", "bdd100k_hf", "coco_val2017", "domestic_trash", "uci_no_garbage"):
        bad = [
            V2Record(
                record_id="bad",
                source=bad_src,
                image_path="/tmp/b.jpg",
                boxes=[],
                width=100,
                height=100,
                sha256="b",
                dhash=1,
                base_stem="b",
            )
        ]
        with pytest.raises(AssertionError, match="Disallowed"):
            assert_all_sources_allowlisted(bad)


def test_rfdetr_coco_91_class_id_mapping() -> None:
    assert 1 in RFDETR_COCO_PERSON_IDS
    assert 0 not in RFDETR_COCO_PERSON_IDS
    assert {2, 3, 4, 6, 8} == RFDETR_COCO_VEHICLE_IDS


def test_load_coco_val2017_permissive_strict_license_and_contamination_filter(
    tmp_path: Path,
) -> None:
    coco_root = tmp_path / "coco_val2017"
    (coco_root / "annotations").mkdir(parents=True)
    (coco_root / "val2017").mkdir(parents=True)

    for fname in ("pv_ok.jpg", "bg_ok.jpg", "nc_skip.jpg", "sa_skip.jpg", "bottle_skip.jpg"):
        Image.fromarray(np.zeros((100, 200, 3), dtype=np.uint8), mode="RGB").save(
            coco_root / "val2017" / fname
        )

    payload = {
        "categories": [
            {"id": 1, "name": "person"},
            {"id": 3, "name": "car"},
            {"id": 44, "name": "bottle"},
            {"id": 18, "name": "dog"},
        ],
        "images": [
            {"id": 1, "file_name": "pv_ok.jpg", "width": 200, "height": 100, "license": 4},
            {"id": 2, "file_name": "bg_ok.jpg", "width": 200, "height": 100, "license": 7},
            {"id": 3, "file_name": "nc_skip.jpg", "width": 200, "height": 100, "license": 1},
            {"id": 4, "file_name": "sa_skip.jpg", "width": 200, "height": 100, "license": 5},
            {"id": 5, "file_name": "bottle_skip.jpg", "width": 200, "height": 100, "license": 4},
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [20, 10, 40, 80], "iscrowd": 0},
            {"id": 2, "image_id": 1, "category_id": 3, "bbox": [100, 20, 60, 40], "iscrowd": 0},
            {"id": 3, "image_id": 2, "category_id": 18, "bbox": [10, 10, 20, 20], "iscrowd": 0},
            {"id": 4, "image_id": 3, "category_id": 1, "bbox": [10, 10, 20, 20], "iscrowd": 0},
            {"id": 5, "image_id": 4, "category_id": 3, "bbox": [10, 10, 20, 20], "iscrowd": 0},
            {"id": 6, "image_id": 5, "category_id": 44, "bbox": [10, 10, 20, 20], "iscrowd": 0},
        ],
    }
    (coco_root / "annotations" / "instances_val2017.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )

    recs, stats = load_coco_val2017_permissive(tmp_path)
    assert len(recs) == 2
    assert stats["dropped_restricted_license"] == 2
    assert stats["dropped_litter_contaminated"] == 1
    assert stats["kept_pv"] == 1
    assert stats["kept_bg"] == 1
    assert all(r.source == "coco_val2017_comm" for r in recs)


def test_load_openimages_ccby_reads_pv_and_bg(tmp_path: Path) -> None:
    oi = tmp_path / "openimages_ccby"
    (oi / "images").mkdir(parents=True)
    (oi / "labels").mkdir(parents=True)
    Image.fromarray(np.zeros((100, 100, 3), dtype=np.uint8), mode="RGB").save(oi / "images" / "a.jpg")
    Image.fromarray(np.zeros((100, 100, 3), dtype=np.uint8), mode="RGB").save(oi / "images" / "b.jpg")
    (oi / "labels" / "a.txt").write_text("0 0.5 0.5 0.2 0.4\n1 0.2 0.2 0.2 0.2\n", encoding="utf-8")
    (oi / "labels" / "b.txt").write_text("", encoding="utf-8")

    recs, stats = load_openimages_ccby(oi)
    assert len(recs) == 2
    assert stats["loaded_pv"] == 1
    assert stats["loaded_bg"] == 1
    assert all(not getattr(r, "needs_autolabel", True) for r in recs)


def test_build_v6_dry_run(capsys: pytest.CaptureFixture[str]) -> None:
    rc = build_v6_main(["--dry-run"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["allowlisted_sources"] == list(ALLOWLISTED_V6_SOURCES)
    assert "visdrone_det" not in payload["allowlisted_sources"]
    assert "bdd100k_hf" not in payload["allowlisted_sources"]
