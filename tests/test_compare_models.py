"""Unit tests for scripts/compare_models.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.compare_models import compare_model_specs, format_comparison_markdown, main


def _make_specs(
    weights: str = "/models/base.pt",
    layers: int = 100,
    parameters: int = 1000,
    gflops: float = 6.24,
    classes: dict[str, str] | None = None,
    layer_weight_stats: dict[str, dict] | None = None,
) -> dict:
    return {
        "weights": weights,
        "layers": layers,
        "parameters": parameters,
        "gradients": 0,
        "gflops": gflops,
        "classes": classes if classes is not None else {"0": "person", "1": "bicycle"},
        "layer_weight_stats": layer_weight_stats if layer_weight_stats is not None else {},
    }


def test_identical_specs_zero_deltas_and_zero_drift() -> None:
    stats = {
        "model.0.conv.weight": {"shape": [16, 3, 3, 3], "mean": -0.003946, "std": 0.285909},
        "model.1.bn.weight": {"shape": [16], "mean": 1.0, "std": 0.05},
    }
    base = _make_specs(weights="/models/yolo26n.pt", layer_weight_stats=stats)
    target = _make_specs(weights="/models/yolo26n.pt", layer_weight_stats=stats)

    diff = compare_model_specs(base, target)

    assert diff["base_weights"] == "/models/yolo26n.pt"
    assert diff["target_weights"] == "/models/yolo26n.pt"
    assert diff["layers_delta"] == 0
    assert diff["parameters_delta"] == 0
    assert diff["gflops_delta"] == 0.0
    assert diff["base_num_classes"] == 2
    assert diff["target_num_classes"] == 2
    assert diff["matched_layers_count"] == 2
    assert diff["shape_changed_layers"] == []
    assert diff["only_in_base_layers"] == []
    assert diff["only_in_target_layers"] == []
    assert diff["drift_summary"] == {
        "mean_abs_mean_drift": 0.0,
        "max_abs_mean_drift": 0.0,
        "mean_abs_std_drift": 0.0,
        "max_abs_std_drift": 0.0,
        "unchanged_layers_count": 2,
    }
    assert len(diff["top_drifted_layers"]) == 2
    assert [item["layer"] for item in diff["top_drifted_layers"]] == [
        "model.0.conv.weight",
        "model.1.bn.weight",
    ]
    assert all(item["combined_drift"] == 0.0 for item in diff["top_drifted_layers"])


def test_finetuned_specs_deltas_alignment_topk_and_tiebreaking() -> None:
    base = _make_specs(
        weights="/models/base.pt",
        layers=454,
        parameters=2572280,
        gflops=6.2412,
        classes={"0": "person", "1": "bicycle", "2": "car", "3": "bus"},
        layer_weight_stats={
            "model.0.conv.weight": {"shape": [16, 3, 3, 3], "mean": 0.100000, "std": 0.200000},
            "model.1.conv.weight": {"shape": [32, 16, 3, 3], "mean": 0.500000, "std": 0.300000},
            "model.2.conv.weight": {"shape": [32, 32, 3, 3], "mean": -0.250000, "std": 0.400000},
            "model.3.bn.weight": {"shape": [32], "mean": 1.000000, "std": 0.000000},
            "model.22.cv3.0.2.weight": {"shape": [80, 64, 1, 1], "mean": 0.01, "std": 0.02},
            "base.only.z": {"shape": [4], "mean": 0.0, "std": 1.0},
            "base.only.a": {"shape": [4], "mean": 0.0, "std": 1.0},
        },
    )
    target = _make_specs(
        weights="/models/finetuned.pt",
        layers=450,
        parameters=2500000,
        gflops=6.12345,
        classes={"0": "person", "1": "vehicle", "2": "litter"},
        layer_weight_stats={
            # combined_drift = 0.02 + 0.03 = 0.05 (tie with model.1.conv.weight, comes first alphabetically)
            "model.0.conv.weight": {"shape": [16, 3, 3, 3], "mean": 0.120000, "std": 0.170000},
            # combined_drift = 0.01 + 0.04 = 0.05
            "model.1.conv.weight": {"shape": [32, 16, 3, 3], "mean": 0.490000, "std": 0.340000},
            # combined_drift = 0.10 + 0.05 = 0.15 (highest)
            "model.2.conv.weight": {"shape": [32, 32, 3, 3], "mean": -0.150000, "std": 0.450000},
            # unchanged
            "model.3.bn.weight": {"shape": [32], "mean": 1.000000, "std": 0.000000},
            # shape changed (detection head)
            "model.22.cv3.0.2.weight": {"shape": [3, 64, 1, 1], "mean": 0.05, "std": 0.09},
            "target.only.b": {"shape": [8], "mean": 0.2, "std": 0.1},
            "target.only.a": {"shape": [8], "mean": 0.2, "std": 0.1},
        },
    )

    diff = compare_model_specs(base, target, top_k=3)

    assert diff["base_layers"] == 454
    assert diff["target_layers"] == 450
    assert diff["layers_delta"] == -4
    assert diff["base_parameters"] == 2572280
    assert diff["target_parameters"] == 2500000
    assert diff["parameters_delta"] == -72280
    assert diff["gflops_delta"] == round(6.12345 - 6.2412, 4)
    assert diff["base_num_classes"] == 4
    assert diff["target_num_classes"] == 3

    assert diff["matched_layers_count"] == 4
    assert diff["shape_changed_layers"] == ["model.22.cv3.0.2.weight"]
    assert diff["only_in_base_layers"] == ["base.only.a", "base.only.z"]
    assert diff["only_in_target_layers"] == ["target.only.a", "target.only.b"]

    # abs_mean_drifts = [0.02, 0.01, 0.10, 0.0] -> sum = 0.13 -> mean = 0.0325, max = 0.10
    # abs_std_drifts  = [0.03, 0.04, 0.05, 0.0] -> sum = 0.12 -> mean = 0.03, max = 0.05
    assert diff["drift_summary"] == {
        "mean_abs_mean_drift": 0.0325,
        "max_abs_mean_drift": 0.1,
        "mean_abs_std_drift": 0.03,
        "max_abs_std_drift": 0.05,
        "unchanged_layers_count": 1,
    }

    assert [item["layer"] for item in diff["top_drifted_layers"]] == [
        "model.2.conv.weight",
        "model.0.conv.weight",
        "model.1.conv.weight",
    ]
    assert diff["top_drifted_layers"][0] == {
        "layer": "model.2.conv.weight",
        "shape": [32, 32, 3, 3],
        "abs_mean_drift": 0.1,
        "abs_std_drift": 0.05,
        "combined_drift": 0.15,
    }
    assert diff["top_drifted_layers"][1]["combined_drift"] == 0.05
    assert diff["top_drifted_layers"][2]["combined_drift"] == 0.05


def test_zero_matched_layers_edge_cases() -> None:
    empty_base = _make_specs(layer_weight_stats={})
    empty_target = _make_specs(layer_weight_stats={})
    diff_empty = compare_model_specs(empty_base, empty_target)

    assert diff_empty["matched_layers_count"] == 0
    assert diff_empty["drift_summary"] == {
        "mean_abs_mean_drift": 0.0,
        "max_abs_mean_drift": 0.0,
        "mean_abs_std_drift": 0.0,
        "max_abs_std_drift": 0.0,
        "unchanged_layers_count": 0,
    }
    assert diff_empty["top_drifted_layers"] == []

    # All common layers have changed shapes; remaining are disjoint
    disjoint_base = _make_specs(
        layer_weight_stats={
            "head.weight": {"shape": [80, 64], "mean": 0.1, "std": 0.2},
            "old.weight": {"shape": [10], "mean": 0.0, "std": 1.0},
        }
    )
    disjoint_target = _make_specs(
        layer_weight_stats={
            "head.weight": {"shape": [3, 64], "mean": 0.3, "std": 0.4},
            "new.weight": {"shape": [10], "mean": 0.0, "std": 1.0},
        }
    )
    diff_disjoint = compare_model_specs(disjoint_base, disjoint_target)

    assert diff_disjoint["matched_layers_count"] == 0
    assert diff_disjoint["shape_changed_layers"] == ["head.weight"]
    assert diff_disjoint["only_in_base_layers"] == ["old.weight"]
    assert diff_disjoint["only_in_target_layers"] == ["new.weight"]
    assert diff_disjoint["drift_summary"]["unchanged_layers_count"] == 0
    assert diff_disjoint["top_drifted_layers"] == []


def test_format_comparison_markdown_contains_expected_sections_and_values() -> None:
    base = _make_specs(
        weights="/models/yolo26n.pt",
        layers=454,
        parameters=2572280,
        gflops=6.24,
        classes={"0": "person", "1": "bicycle"},
        layer_weight_stats={
            "model.0.conv.weight": {"shape": [16, 3, 3, 3], "mean": 0.1, "std": 0.2},
            "head.weight": {"shape": [80, 64], "mean": 0.1, "std": 0.2},
        },
    )
    target = _make_specs(
        weights="/experiments/run1/weights/best.pt",
        layers=454,
        parameters=2560000,
        gflops=6.20,
        classes={"0": "person", "1": "vehicle", "2": "litter"},
        layer_weight_stats={
            "model.0.conv.weight": {"shape": [16, 3, 3, 3], "mean": 0.25, "std": 0.30},
            "head.weight": {"shape": [3, 64], "mean": 0.0, "std": 0.1},
        },
    )
    diff = compare_model_specs(base, target)
    md = format_comparison_markdown(diff)

    assert "# Model Comparison Summary" in md
    assert "## Architecture & Complexity" in md
    assert "## Layer Alignment & Drift Summary" in md
    assert "### Shape-Changed Layers" in md
    assert "## Top Drifted Layers" in md
    assert "/models/yolo26n.pt" in md
    assert "/experiments/run1/weights/best.pt" in md
    assert "2,572,280" in md
    assert "2,560,000" in md
    assert "-12,280" in md
    assert "head.weight" in md
    assert "model.0.conv.weight" in md
    assert "0.250000" in md


def test_cli_default_and_custom_json_out(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base_dir = tmp_path / "base"
    target_dir = tmp_path / "target"
    base_dir.mkdir()
    target_dir.mkdir()

    base_path = base_dir / "model_specs.json"
    target_path = target_dir / "model_specs.json"

    base_path.write_text(
        json.dumps(
            _make_specs(
                weights="base.pt",
                layer_weight_stats={
                    "l1": {"shape": [4], "mean": 0.0, "std": 1.0},
                },
            )
        ),
        encoding="utf-8",
    )
    target_path.write_text(
        json.dumps(
            _make_specs(
                weights="target.pt",
                layer_weight_stats={
                    "l1": {"shape": [4], "mean": 0.5, "std": 1.25},
                },
            )
        ),
        encoding="utf-8",
    )

    rc = main(["--base", str(base_path), "--target", str(target_path)])
    assert rc == 0

    default_out = target_dir / "model_diff.json"
    assert default_out.exists()
    loaded = json.loads(default_out.read_text(encoding="utf-8"))
    assert loaded["drift_summary"]["mean_abs_mean_drift"] == 0.5
    assert loaded["drift_summary"]["mean_abs_std_drift"] == 0.25

    captured = capsys.readouterr()
    assert "# Model Comparison Summary" in captured.out
    assert "l1" in captured.out

    custom_out = tmp_path / "nested" / "custom_diff.json"
    rc_custom = main(
        [
            "--base",
            str(base_path),
            "--target",
            str(target_path),
            "--json-out",
            str(custom_out),
        ]
    )
    assert rc_custom == 0
    assert custom_out.exists()
