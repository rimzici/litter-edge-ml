"""Unit tests for scripts/prepare_edge_calibration.py and scripts/verify_onnx_parity.py."""

from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.prepare_edge_calibration import (
    DEGRADED_PROFILES,
    main as calib_main,
    prepare_calibration_dataset,
    select_calibration_images,
)
from scripts.verify_onnx_parity import (
    compute_parity_metrics,
    decode_onnx_yolo_output,
    letterbox_image,
    validate_onnx_io_shapes,
)


def _create_textured_image(path: Path, size: tuple[int, int] = (240, 180), seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(path)


def _build_temp_yolo_dataset(root: Path) -> None:
    val_dir = root / "images" / "val"
    train_dir = root / "images" / "train"
    val_dir.mkdir(parents=True)
    train_dir.mkdir(parents=True)

    # 12 images in val across 3 sources (4 each)
    for idx in range(4):
        _create_textured_image(val_dir / f"taco_kaggle_{idx}.jpg", seed=10 + idx)
        _create_textured_image(val_dir / f"plitterstreet_ATT1_{idx}.jpg", seed=20 + idx)
        _create_textured_image(val_dir / f"bdd100k_hf_clip{idx}__000{idx}.jpg", seed=30 + idx)

    # 12 images in train across 3 sources (4 each)
    for idx in range(4):
        _create_textured_image(train_dir / f"taco_kaggle_tr_{idx}.jpg", seed=40 + idx)
        _create_textured_image(train_dir / f"uavvaste_hf_{idx}.png", seed=50 + idx)
        _create_textured_image(train_dir / f"visdrone_det_{idx}.jpg", seed=60 + idx)


class TestPrepareEdgeCalibration:
    def test_prefers_val_then_train_80_20_split_manifest_and_exec_scripts(
        self, tmp_path: Path
    ) -> None:
        dataset_dir = tmp_path / "v4"
        _build_temp_yolo_dataset(dataset_dir)
        exports_dir = tmp_path / "exports"
        output_dir = exports_dir / "int8_calib_20"

        rc = calib_main(
            [
                "--dataset-dir",
                str(dataset_dir),
                "--output-dir",
                str(output_dir),
                "--num-images",
                "20",
                "--degraded-frac",
                "0.20",
                "--imgsz",
                "960",
                "--seed",
                "42",
            ]
        )
        assert rc == 0

        manifest_path = output_dir / "calibration_manifest.json"
        assert manifest_path.is_file()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        assert manifest["total_images"] == 20
        assert manifest["clean_count"] == 16
        assert manifest["degraded_count"] == 4
        assert manifest["split_counts"] == {"train": 8, "val": 12}
        assert manifest["profile_counts"]["clean"] == 16
        for prof in DEGRADED_PROFILES:
            assert manifest["profile_counts"][prof] == 1

        # Verify JPEGs written to output_dir
        jpgs = list(output_dir.glob("*.jpg"))
        assert len(jpgs) == 20
        with Image.open(jpgs[0]) as im:
            assert im.mode == "RGB"

        # Verify executable compile scripts exist in output_dir.parent
        jetson_sh = exports_dir / "compile_jetson_trt.sh"
        hailo_sh = exports_dir / "compile_hailo_hef.sh"
        assert jetson_sh.is_file()
        assert hailo_sh.is_file()
        assert os.stat(jetson_sh).st_mode & stat.S_IXUSR
        assert os.stat(hailo_sh).st_mode & stat.S_IXUSR

        jetson_txt = jetson_sh.read_text(encoding="utf-8")
        hailo_txt = hailo_sh.read_text(encoding="utf-8")
        assert "trtexec" in jetson_txt
        assert "--int8" in jetson_txt and "--fp16" in jetson_txt
        assert "hailo parser onnx" in hailo_txt
        assert "hailo optimize" in hailo_txt
        assert "hailo compiler" in hailo_txt

    def test_deterministic_selection_and_invalid_degraded_frac(self, tmp_path: Path) -> None:
        dataset_dir = tmp_path / "v4"
        _build_temp_yolo_dataset(dataset_dir)

        sel_a = select_calibration_images(dataset_dir, num_images=10, seed=42)
        sel_b = select_calibration_images(dataset_dir, num_images=10, seed=42)
        assert sel_a == sel_b
        assert all(split == "val" for split, _p in sel_a)

        with pytest.raises(ValueError, match="degraded_frac"):
            prepare_calibration_dataset(
                dataset_dir=dataset_dir,
                output_dir=tmp_path / "bad",
                num_images=5,
                degraded_frac=1.5,
            )


class TestVerifyOnnxParityHelpers:
    def test_validate_onnx_io_shapes_positive_and_errors(self) -> None:
        nc, anchors = validate_onnx_io_shapes([1, 3, 960, 960], [1, 7, 18900], imgsz=960)
        assert (nc, anchors) == (3, 18900)

        with pytest.raises(ValueError, match="input shape mismatch"):
            validate_onnx_io_shapes([1, 3, 640, 640], [1, 7, 8400], imgsz=960)

        with pytest.raises(ValueError, match="input shape mismatch"):
            validate_onnx_io_shapes(["batch", 3, 640, 640], [1, 7, 8400], imgsz=640)

        with pytest.raises(ValueError, match="output rank mismatch"):
            validate_onnx_io_shapes([1, 3, 640, 640], [1, 8400], imgsz=640)

        with pytest.raises(ValueError, match="output shape mismatch"):
            validate_onnx_io_shapes([1, 3, 640, 640], [1, 4, 8400], imgsz=640)

    def test_decode_onnx_yolo_output_positive_nms_and_letterbox_unscale(self) -> None:
        # Image is 640x480 -> letterboxed to 640x640: scale=1.0, pad=(0, 80)
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        blob, scale, pad_xy = letterbox_image(img, imgsz=640)
        assert blob.shape == (1, 3, 640, 640)
        assert scale == pytest.approx(1.0)
        assert pad_xy == (0.0, 80.0)

        # Synthetic [1, 7, 4] one2many output:
        # anchor 0: person (cls 0, conf 0.90) at letterbox (cx=100, cy=180, w=40, h=60) -> orig (80, 70, 120, 130)
        # anchor 1: overlapping duplicate person (conf 0.70) -> suppressed by NMS
        # anchor 2: litter (cls 2, conf 0.80) at letterbox (cx=300, cy=380, w=20, h=20) -> orig (290, 290, 310, 310)
        # anchor 3: low-conf noise (conf 0.10) -> filtered out
        raw = np.zeros((1, 7, 4), dtype=np.float32)
        raw[0, :, 0] = [100.0, 180.0, 40.0, 60.0, 0.90, 0.05, 0.02]
        raw[0, :, 1] = [102.0, 181.0, 40.0, 60.0, 0.70, 0.02, 0.01]
        raw[0, :, 2] = [300.0, 380.0, 20.0, 20.0, 0.05, 0.05, 0.80]
        raw[0, :, 3] = [50.0, 100.0, 10.0, 10.0, 0.10, 0.05, 0.02]

        dets = decode_onnx_yolo_output(
            raw,
            orig_w=640,
            orig_h=480,
            imgsz=640,
            conf_thresh=0.25,
            iou_thresh=0.45,
            scale=scale,
            pad_xy=pad_xy,
        )
        assert len(dets) == 2
        assert dets[0][0] == 0
        assert dets[0][1:5] == pytest.approx((80.0, 70.0, 120.0, 130.0))
        assert dets[0][5] == pytest.approx(0.90)
        assert dets[1][0] == 2
        assert dets[1][1:5] == pytest.approx((290.0, 290.0, 310.0, 310.0))
        assert dets[1][5] == pytest.approx(0.80)

    def test_decode_onnx_empty_and_shape_mismatch_errors(self) -> None:
        empty_raw = np.zeros((1, 7, 10), dtype=np.float32)
        assert decode_onnx_yolo_output(empty_raw, orig_w=640, orig_h=480, imgsz=640) == []

        with pytest.raises(ValueError, match="Expected ONNX output shape"):
            decode_onnx_yolo_output(np.zeros((7, 10), dtype=np.float32), orig_w=640, orig_h=480, imgsz=640)

        with pytest.raises(ValueError, match="Expected ONNX output shape"):
            decode_onnx_yolo_output(np.zeros((2, 7, 10), dtype=np.float32), orig_w=640, orig_h=480, imgsz=640)

        with pytest.raises(ValueError, match="Expected ONNX output shape"):
            decode_onnx_yolo_output(np.zeros((1, 4, 10), dtype=np.float32), orig_w=640, orig_h=480, imgsz=640)

    def test_compute_parity_metrics_positive_empty_and_mismatch(self) -> None:
        pt_preds = {
            "img1": [(0, 10.0, 10.0, 50.0, 50.0, 0.90), (2, 100.0, 100.0, 120.0, 120.0, 0.80)],
            "img2": [],
        }
        onnx_preds = {
            "img1": [(0, 10.0, 10.0, 50.0, 50.0, 0.88), (1, 100.0, 100.0, 120.0, 120.0, 0.80)],  # cls 1 != cls 2
            "img2": [],
        }
        metrics = compute_parity_metrics(pt_preds, onnx_preds, iou_thresh=0.50)
        assert metrics["pt_total"] == 2
        assert metrics["onnx_total"] == 2
        assert metrics["matched"] == 1
        assert metrics["recall"] == pytest.approx(0.5)
        assert metrics["precision"] == pytest.approx(0.5)
        assert metrics["mean_iou"] == pytest.approx(1.0)
        assert metrics["mean_abs_conf_diff"] == pytest.approx(0.02)

        empty_metrics = compute_parity_metrics({"img0": []}, {"img0": []})
        assert empty_metrics["recall"] == pytest.approx(1.0)
        assert empty_metrics["precision"] == pytest.approx(1.0)
        assert empty_metrics["matched"] == 0
