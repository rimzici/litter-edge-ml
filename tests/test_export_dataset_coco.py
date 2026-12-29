"""Unit tests for scripts/export_dataset_coco.py."""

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

from scripts.export_dataset_coco import (
    export_yolo_to_coco,
    yolo_box_to_coco_xywh,
)


def _make_mini_yolo_dataset(root: Path) -> Path:
    for split in ("train", "val", "test"):
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)

    # train: 1 labeled image (with 1 valid box, 1 OOB clipped box, 1 degenerate box) + 1 empty bg
    Image.fromarray(np.zeros((100, 200, 3), dtype=np.uint8), mode="RGB").save(
        root / "images" / "train" / "img_1.jpg"
    )
    (root / "labels" / "train" / "img_1.txt").write_text(
        "0 0.5 0.5 0.2 0.4\n"
        "2 0.05 0.5 0.2 0.2\n"
        "1 0.5 0.5 0.0 0.2\n"
        "99 0.5 0.5 0.1 0.1\n",
        encoding="utf-8",
    )
    Image.fromarray(np.zeros((100, 100, 3), dtype=np.uint8), mode="RGB").save(
        root / "images" / "train" / "img_bg.jpg"
    )
    # empty label file -> valid background image
    (root / "labels" / "train" / "img_bg.txt").write_text("", encoding="utf-8")

    # val & test: 1 image each
    for split in ("val", "test"):
        Image.fromarray(np.zeros((80, 120, 3), dtype=np.uint8), mode="RGB").save(
            root / "images" / split / f"{split}_1.jpg"
        )
        (root / "labels" / split / f"{split}_1.txt").write_text(
            "2 0.5 0.5 0.25 0.25\n", encoding="utf-8"
        )

    yaml_path = root / "dataset.yaml"
    yaml_path.write_text(
        f"path: {root}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: person\n"
        "  1: vehicle\n"
        "  2: litter\n",
        encoding="utf-8",
    )
    return yaml_path


def test_yolo_box_to_coco_xywh_clipping_and_degenerate() -> None:
    assert yolo_box_to_coco_xywh(0.5, 0.5, 0.2, 0.4, 200, 100) == pytest.approx(
        (80.0, 30.0, 40.0, 40.0)
    )
    # Left edge clipped to x=0
    assert yolo_box_to_coco_xywh(0.05, 0.5, 0.2, 0.2, 200, 100) == pytest.approx(
        (0.0, 40.0, 30.0, 20.0)
    )
    assert yolo_box_to_coco_xywh(0.5, 0.5, 0.0, 0.2, 200, 100) is None
    assert yolo_box_to_coco_xywh(2.0, 0.5, 0.2, 0.2, 200, 100) is None


def test_export_coco_layout_and_zero_copy_symlinks(tmp_path: Path) -> None:
    yaml_path = _make_mini_yolo_dataset(tmp_path / "yolo")
    out_dir = tmp_path / "coco_std"
    summary = export_yolo_to_coco(yaml_path, out_dir, layout="coco")

    assert summary["splits"]["train"]["images"] == 2
    assert summary["splits"]["train"]["annotations"] == 2
    assert summary["splits"]["train"]["empty_images"] == 1
    assert summary["splits"]["train"]["skipped_boxes"] == 2

    sym = out_dir / "train" / "img_1.jpg"
    assert sym.is_symlink()
    assert sym.resolve() == (tmp_path / "yolo" / "images" / "train" / "img_1.jpg").resolve()

    train_json = json.loads((out_dir / "annotations" / "instances_train.json").read_text(encoding="utf-8"))
    assert len(train_json["categories"]) == 3
    assert len(train_json["images"]) == 2
    assert len(train_json["annotations"]) == 2


def test_export_roboflow_layout_maps_val_to_valid(tmp_path: Path) -> None:
    yaml_path = _make_mini_yolo_dataset(tmp_path / "yolo")
    out_dir = tmp_path / "coco_rf"
    export_yolo_to_coco(yaml_path, out_dir, layout="roboflow")

    assert (out_dir / "train" / "_annotations.coco.json").is_file()
    assert (out_dir / "valid" / "_annotations.coco.json").is_file()
    assert (out_dir / "test" / "_annotations.coco.json").is_file()
    assert (out_dir / "valid" / "val_1.jpg").is_symlink()


def test_export_invalid_layout_raises(tmp_path: Path) -> None:
    yaml_path = _make_mini_yolo_dataset(tmp_path / "yolo")
    with pytest.raises(ValueError, match="Unknown layout"):
        export_yolo_to_coco(yaml_path, tmp_path / "bad", layout="voc")
