"""Compare two model specification JSON files produced by inspect_model.py."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def compare_model_specs(
    base_specs: dict[str, Any],
    target_specs: dict[str, Any],
    top_k: int = 10,
) -> dict[str, Any]:
    """Compare base and target model specs and compute architecture/weight drift."""
    base_layers = int(base_specs.get("layers", 0))
    target_layers = int(target_specs.get("layers", 0))
    base_parameters = int(base_specs.get("parameters", 0))
    target_parameters = int(target_specs.get("parameters", 0))
    base_gflops = float(base_specs.get("gflops", 0.0))
    target_gflops = float(target_specs.get("gflops", 0.0))

    base_classes = base_specs.get("classes") or {}
    target_classes = target_specs.get("classes") or {}

    base_stats: dict[str, dict[str, Any]] = base_specs.get("layer_weight_stats") or {}
    target_stats: dict[str, dict[str, Any]] = target_specs.get("layer_weight_stats") or {}

    base_keys = set(base_stats.keys())
    target_keys = set(target_stats.keys())

    only_in_base_layers = sorted(base_keys - target_keys)
    only_in_target_layers = sorted(target_keys - base_keys)
    common_layers = sorted(base_keys & target_keys)

    shape_changed_layers: list[str] = []
    matched_drifts: list[dict[str, Any]] = []
    abs_mean_drifts: list[float] = []
    abs_std_drifts: list[float] = []
    unchanged_layers_count = 0

    for layer in common_layers:
        base_entry = base_stats[layer]
        target_entry = target_stats[layer]
        base_shape = list(base_entry.get("shape", []))
        target_shape = list(target_entry.get("shape", []))

        if base_shape != target_shape:
            shape_changed_layers.append(layer)
            continue

        abs_mean_drift = round(abs(float(target_entry["mean"]) - float(base_entry["mean"])), 6)
        abs_std_drift = round(abs(float(target_entry["std"]) - float(base_entry["std"])), 6)
        combined_drift = round(abs_mean_drift + abs_std_drift, 6)

        if abs_mean_drift == 0.0 and abs_std_drift == 0.0:
            unchanged_layers_count += 1

        abs_mean_drifts.append(abs_mean_drift)
        abs_std_drifts.append(abs_std_drift)
        matched_drifts.append(
            {
                "layer": layer,
                "shape": target_shape,
                "abs_mean_drift": abs_mean_drift,
                "abs_std_drift": abs_std_drift,
                "combined_drift": combined_drift,
            }
        )

    matched_layers_count = len(matched_drifts)
    if matched_layers_count > 0:
        drift_summary = {
            "mean_abs_mean_drift": round(sum(abs_mean_drifts) / matched_layers_count, 6),
            "max_abs_mean_drift": round(max(abs_mean_drifts), 6),
            "mean_abs_std_drift": round(sum(abs_std_drifts) / matched_layers_count, 6),
            "max_abs_std_drift": round(max(abs_std_drifts), 6),
            "unchanged_layers_count": unchanged_layers_count,
        }
    else:
        drift_summary = {
            "mean_abs_mean_drift": 0.0,
            "max_abs_mean_drift": 0.0,
            "mean_abs_std_drift": 0.0,
            "max_abs_std_drift": 0.0,
            "unchanged_layers_count": 0,
        }

    sorted_drifts = sorted(
        matched_drifts,
        key=lambda item: (-item["combined_drift"], item["layer"]),
    )
    top_drifted_layers = sorted_drifts[: max(0, top_k)]

    return {
        "base_weights": base_specs.get("weights", ""),
        "target_weights": target_specs.get("weights", ""),
        "base_layers": base_layers,
        "target_layers": target_layers,
        "layers_delta": target_layers - base_layers,
        "base_parameters": base_parameters,
        "target_parameters": target_parameters,
        "parameters_delta": target_parameters - base_parameters,
        "base_gflops": base_gflops,
        "target_gflops": target_gflops,
        "gflops_delta": round(target_gflops - base_gflops, 4),
        "base_num_classes": len(base_classes),
        "target_num_classes": len(target_classes),
        "matched_layers_count": matched_layers_count,
        "shape_changed_layers": shape_changed_layers,
        "only_in_base_layers": only_in_base_layers,
        "only_in_target_layers": only_in_target_layers,
        "drift_summary": drift_summary,
        "top_drifted_layers": top_drifted_layers,
    }


def format_comparison_markdown(diff: dict[str, Any]) -> str:
    """Format a model comparison dictionary into a concise Markdown summary."""
    drift = diff["drift_summary"]
    lines = [
        "# Model Comparison Summary",
        "",
        f"- **Base**: `{diff['base_weights']}`",
        f"- **Target**: `{diff['target_weights']}`",
        "",
        "## Architecture & Complexity",
        "",
        "| Metric | Base | Target | Delta |",
        "| --- | ---: | ---: | ---: |",
        f"| Layers | {diff['base_layers']} | {diff['target_layers']} | {diff['layers_delta']:+d} |",
        f"| Parameters | {diff['base_parameters']:,} | {diff['target_parameters']:,} | {diff['parameters_delta']:+,d} |",
        f"| GFLOPs | {diff['base_gflops']:.4f} | {diff['target_gflops']:.4f} | {diff['gflops_delta']:+.4f} |",
        f"| Classes | {diff['base_num_classes']} | {diff['target_num_classes']} | {diff['target_num_classes'] - diff['base_num_classes']:+d} |",
        "",
        "## Layer Alignment & Drift Summary",
        "",
        f"- **Matched layers**: {diff['matched_layers_count']} (unchanged: {drift['unchanged_layers_count']})",
        f"- **Shape-changed layers**: {len(diff['shape_changed_layers'])}",
        f"- **Only in base**: {len(diff['only_in_base_layers'])}",
        f"- **Only in target**: {len(diff['only_in_target_layers'])}",
        f"- **Mean |Δmean|**: {drift['mean_abs_mean_drift']:.6f} (max: {drift['max_abs_mean_drift']:.6f})",
        f"- **Mean |Δstd|**: {drift['mean_abs_std_drift']:.6f} (max: {drift['max_abs_std_drift']:.6f})",
    ]

    if diff["shape_changed_layers"]:
        lines.extend(["", "### Shape-Changed Layers", ""])
        for layer in diff["shape_changed_layers"]:
            lines.append(f"- `{layer}`")

    if diff["top_drifted_layers"]:
        lines.extend(
            [
                "",
                "## Top Drifted Layers",
                "",
                "| Layer | Shape | |Δmean| | |Δstd| | Combined Drift |",
                "| --- | --- | ---: | ---: | ---: |",
            ]
        )
        for item in diff["top_drifted_layers"]:
            lines.append(
                f"| `{item['layer']}` | `{item['shape']}` | "
                f"{item['abs_mean_drift']:.6f} | {item['abs_std_drift']:.6f} | {item['combined_drift']:.6f} |"
            )

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for comparing two model_specs.json files."""
    parser = argparse.ArgumentParser(description="Compare two model_specs.json files.")
    parser.add_argument("--base", type=Path, required=True, help="Path to base model_specs.json")
    parser.add_argument("--target", type=Path, required=True, help="Path to target model_specs.json")
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Output JSON path (default: <target_parent>/model_diff.json)",
    )
    parser.add_argument("--top-k", type=int, default=10, help="Number of top drifted layers to include")
    args = parser.parse_args(argv)

    with args.base.open("r", encoding="utf-8") as f:
        base_specs = json.load(f)
    with args.target.open("r", encoding="utf-8") as f:
        target_specs = json.load(f)

    diff = compare_model_specs(base_specs, target_specs, top_k=args.top_k)

    json_out = args.json_out if args.json_out is not None else args.target.parent / "model_diff.json"
    json_out.parent.mkdir(parents=True, exist_ok=True)
    with json_out.open("w", encoding="utf-8") as f:
        json.dump(diff, f, indent=2)

    print(format_comparison_markdown(diff))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
