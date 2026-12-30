"""Export a zero-copy real-only subset of Dataset v6 (excluding syn_ctx/syn_env) for ablation."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_EXCLUDED_PREFIXES: tuple[str, ...] = ("syn_ctx", "syn_env")


def _safe_symlink(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        if dst.is_symlink() and dst.resolve() == src.resolve():
            return
        dst.unlink()
    os.symlink(src, dst)


def export_ablation_subset(
    source_yaml: Path,
    out_dir: Path,
    yaml_out: Path,
    excluded_prefixes: tuple[str, ...] = DEFAULT_EXCLUDED_PREFIXES,
) -> dict[str, Any]:
    """Create a symlinked dataset excluding train items starting with ``excluded_prefixes``."""
    cfg = yaml.safe_load(source_yaml.read_text(encoding="utf-8")) or {}
    base_dir = Path(str(cfg["path"]))
    if not base_dir.is_absolute():
        base_dir = (source_yaml.parent / base_dir).resolve()

    stats: dict[str, Any] = {
        "source_dir": str(base_dir),
        "out_dir": str(out_dir),
        "excluded_prefixes": list(excluded_prefixes),
        "splits": {},
    }

    for split_key, split_name in (("train", "train"), ("val", "val"), ("test", "test")):
        rel = str(cfg.get(split_key, f"images/{split_name}"))
        src_img_dir = base_dir / rel
        src_lbl_dir = base_dir / "labels" / Path(rel).name
        dst_img_dir = out_dir / "images" / Path(rel).name
        dst_lbl_dir = out_dir / "labels" / Path(rel).name
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        kept = 0
        excluded = 0
        if src_img_dir.is_dir():
            for img_path in sorted(src_img_dir.iterdir()):
                if not img_path.is_file():
                    continue
                if split_name == "train" and any(
                    img_path.name.startswith(pref) for pref in excluded_prefixes
                ):
                    excluded += 1
                    continue
                _safe_symlink(img_path, dst_img_dir / img_path.name)
                lbl_path = src_lbl_dir / f"{img_path.stem}.txt"
                if lbl_path.is_file():
                    _safe_symlink(lbl_path, dst_lbl_dir / lbl_path.name)
                kept += 1
        stats["splits"][split_name] = {"kept": kept, "excluded": excluded}

    out_yaml = {
        "path": str(out_dir),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": int(cfg.get("nc", 3)),
        "names": cfg.get("names", {0: "person", 1: "vehicle", 2: "litter"}),
    }
    yaml_out.parent.mkdir(parents=True, exist_ok=True)
    yaml_out.write_text(yaml.safe_dump(out_yaml, sort_keys=False), encoding="utf-8")
    stats["yaml_out"] = str(yaml_out)
    return stats


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export zero-copy real-only v6 ablation subset (excluding synthetic prefixes)."
    )
    parser.add_argument(
        "--source-yaml",
        type=Path,
        default=REPO_ROOT / "configs" / "dataset_v6.yaml",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "data" / "datasets" / "v6_real_only",
    )
    parser.add_argument(
        "--yaml-out",
        type=Path,
        default=REPO_ROOT / "configs" / "dataset_v6_real_only.yaml",
    )
    parser.add_argument(
        "--exclude-prefixes",
        default="syn_ctx,syn_env",
        help="Comma-separated filename prefixes to drop from train split.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    prefixes = tuple(p.strip() for p in args.exclude_prefixes.split(",") if p.strip())
    stats = export_ablation_subset(
        source_yaml=args.source_yaml,
        out_dir=args.out_dir,
        yaml_out=args.yaml_out,
        excluded_prefixes=prefixes,
    )
    print(yaml.safe_dump(stats, sort_keys=False).strip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
