"""Unit tests for scripts/sweep_eval_thresholds.py."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.sweep_eval_thresholds import (
    evaluate_thresholds_on_predictions,
    format_sweep_markdown,
    parse_thresholds,
)


def test_parse_thresholds_sorts_dedups_and_validates() -> None:
    assert parse_thresholds("0.5, 0.25, 0.40, 0.25") == [0.25, 0.4, 0.5]
    with pytest.raises(ValueError, match="between|in \\(0, 1\\)"):
        parse_thresholds("0.0,0.5")
    with pytest.raises(ValueError, match="in \\(0, 1\\)"):
        parse_thresholds("0.5,1.0")
    with pytest.raises(ValueError, match="At least one"):
        parse_thresholds(" , ")


def test_evaluate_thresholds_selects_best_f1_and_low_fppi() -> None:
    gt_by_img = {
        "pos": [(2, 10.0, 10.0, 50.0, 50.0), (0, 100.0, 100.0, 200.0, 300.0)],
        "neg": [],
    }
    preds_by_img = {
        "pos": [
            (2, 10.0, 10.0, 50.0, 50.0, 0.60),  # TP litter
            (0, 100.0, 100.0, 200.0, 300.0, 0.80),  # TP person
        ],
        "neg": [
            (2, 5.0, 5.0, 25.0, 25.0, 0.32),  # FP at 0.25/0.30, gone at >=0.35
        ],
    }
    img_sizes = {"pos": (640, 640), "neg": (640, 640)}

    res = evaluate_thresholds_on_predictions(
        gt_by_img,
        preds_by_img,
        img_sizes,
        thresholds=[0.25, 0.35, 0.50],
        target_fppi=0.25,
    )
    assert res["best_f1_threshold"] == pytest.approx(0.50)
    assert res["low_fppi_threshold"] == pytest.approx(0.50)
    rows = {r["threshold"]: r for r in res["rows"]}
    assert rows[0.25]["hard_neg_fppi"] == pytest.approx(1.0)
    assert rows[0.35]["hard_neg_fppi"] == pytest.approx(0.0)
    assert rows[0.35]["per_class"]["litter"]["f1"] == pytest.approx(1.0)

    md = format_sweep_markdown({"model": "m.pth", "data": "d.yaml", "num_images": 2, **res})
    assert "Confidence Threshold Sweep Report" in md
    assert "| 0.35 |" in md


def test_evaluate_thresholds_fallback_when_none_under_target_fppi() -> None:
    gt_by_img = {"pos": [(2, 10.0, 10.0, 50.0, 50.0)], "neg": []}
    preds_by_img = {
        "pos": [(2, 10.0, 10.0, 50.0, 50.0, 0.90)],
        "neg": [
            (2, 1.0, 1.0, 10.0, 10.0, 0.80),
            (2, 20.0, 20.0, 30.0, 30.0, 0.30),
        ],
    }
    res = evaluate_thresholds_on_predictions(
        gt_by_img,
        preds_by_img,
        {"pos": (640, 640), "neg": (640, 640)},
        thresholds=[0.25, 0.50],
        target_fppi=0.25,
    )
    assert res["low_fppi_threshold"] == pytest.approx(0.50)
