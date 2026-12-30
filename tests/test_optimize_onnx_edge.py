"""Unit tests for scripts/optimize_onnx_edge.py."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.optimize_onnx_edge import compute_box_parity, slim_and_convert_fp16


def test_compute_box_parity_exact_partial_and_mismatch() -> None:
    ref = [[(0, 10.0, 10.0, 50.0, 50.0, 0.9), (2, 100.0, 100.0, 140.0, 140.0, 0.8)]]
    cand = [[(0, 11.0, 10.0, 51.0, 50.0, 0.89), (1, 100.0, 100.0, 140.0, 140.0, 0.75)]]
    res = compute_box_parity(ref, cand, iou_thresh=0.50)
    assert res["tp"] == 1
    assert res["fp"] == 1
    assert res["fn"] == 1
    assert res["precision"] == pytest.approx(0.5)
    assert res["recall"] == pytest.approx(0.5)
    assert res["mean_iou"] > 0.9

    empty = compute_box_parity([[]], [[]])
    assert empty["precision"] == pytest.approx(1.0)
    assert empty["recall"] == pytest.approx(1.0)

    with pytest.raises(ValueError, match="length mismatch"):
        compute_box_parity(ref, [])


def test_slim_and_convert_fp16_missing_input_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="not found"):
        slim_and_convert_fp16(tmp_path / "missing.onnx", tmp_path / "out.onnx")
