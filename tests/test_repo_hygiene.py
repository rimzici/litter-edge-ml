"""Unit tests for scripts/repo_hygiene.py."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.repo_hygiene import (
    check_docs_root_hygiene,
    check_journal_bloat,
    check_model_registry,
    scan_local_bloat,
)


def test_check_journal_bloat(tmp_path: Path) -> None:
    j = tmp_path / "JOURNAL.md"
    j.write_text("\n".join(f"line {i}" for i in range(50)), encoding="utf-8")
    assert check_journal_bloat(j, max_lines=300)["ok"] is True
    assert check_journal_bloat(j, max_lines=20)["ok"] is False
    assert check_journal_bloat(tmp_path / "missing.md")["ok"] is False


def test_check_docs_root_hygiene(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "PLAN.md").write_text("# Plan\n", encoding="utf-8")
    assert check_docs_root_hygiene(docs)["ok"] is True

    (docs / "quality_stress_v6_exp010.md").write_text("bad\n", encoding="utf-8")
    (docs / "threshold_sweep_v6_exp010.md").write_text("bad\n", encoding="utf-8")
    res = check_docs_root_hygiene(docs)
    assert res["ok"] is False
    assert res["offenders"] == ["quality_stress_v6_exp010.md", "threshold_sweep_v6_exp010.md"]


def test_check_model_registry_valid_and_invalid(tmp_path: Path) -> None:
    hw_dir = tmp_path / "configs" / "hardware"
    hw_dir.mkdir(parents=True)
    (hw_dir / "jetson.yaml").write_text("id: jetson_orin_nano\n", encoding="utf-8")
    w = tmp_path / "experiments" / "e1" / "weights"
    w.mkdir(parents=True)
    (w / "best.pth.dvc").write_text("outs:\n", encoding="utf-8")

    reg = tmp_path / "configs" / "models.yaml"
    reg.write_text(
        "profiles:\n"
        "  good:\n"
        "    status: active\n"
        "    license: Apache-2.0\n"
        "    targets: [jetson_orin_nano]\n"
        "    weights_dvc: experiments/e1/weights/best.pth.dvc\n",
        encoding="utf-8",
    )
    assert check_model_registry(reg, hw_dir, tmp_path)["ok"] is True

    reg.write_text(
        "profiles:\n"
        "  bad:\n"
        "    status: active\n"
        "    targets: [nonexistent_hw]\n"
        "    weights: missing.pth\n",
        encoding="utf-8",
    )
    bad = check_model_registry(reg, hw_dir, tmp_path)
    assert bad["ok"] is False
    assert len(bad["issues"]) == 3


def test_scan_local_bloat_detects_stray_artifacts(tmp_path: Path) -> None:
    (tmp_path / "experiments" / "exp_x").mkdir(parents=True)
    (tmp_path / "experiments" / "exp_x" / "ep0.ckpt").write_bytes(b"x" * 1024)
    (tmp_path / "experiments" / "detect" / "predict").mkdir(parents=True)
    (tmp_path / "experiments" / "detect" / "predict" / "out.jpg").write_bytes(b"y" * 1024)
    raw = tmp_path / "data" / "raw_datasets"
    (raw / "foo").mkdir(parents=True)
    (raw / "foo.zip").write_bytes(b"z" * 2048)

    res = scan_local_bloat(tmp_path, recording_retention_days=14)
    kinds = {f["kind"] for f in res["findings"]}
    assert kinds == {"stray_ckpt", "nested_detect_dir", "redundant_raw_zip"}
    assert res["finding_count"] == 3
