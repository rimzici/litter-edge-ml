"""Automated anti-bloat and registry hygiene checker for litter-edge-ml."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
_FLAT_DOCS_BLOCKLIST_PREFIXES: tuple[str, ...] = (
    "quality_stress_",
    "threshold_sweep_",
    "dataset_audit_",
)


def check_journal_bloat(journal_path: Path, max_lines: int = 300) -> dict[str, Any]:
    """Verify active ``docs/JOURNAL.md`` stays within the line budget."""
    if not journal_path.is_file():
        return {"ok": False, "path": str(journal_path), "lines": 0, "max_lines": max_lines, "error": "missing"}
    line_count = len(journal_path.read_text(encoding="utf-8").splitlines())
    return {
        "ok": line_count <= max_lines,
        "path": str(journal_path),
        "lines": line_count,
        "max_lines": int(max_lines),
        "action": (
            "Rotate older milestones into docs/journal/<YYYY-MM>_<milestone>.md"
            if line_count > max_lines
            else "ok"
        ),
    }


def check_docs_root_hygiene(docs_dir: Path) -> dict[str, Any]:
    """Flag per-run reports placed flat inside ``docs/`` instead of ``experiments/<run>/reports/``."""
    if not docs_dir.is_dir():
        return {"ok": False, "path": str(docs_dir), "offenders": [], "error": "missing"}
    offenders = sorted(
        p.name
        for p in docs_dir.iterdir()
        if p.is_file() and any(p.name.startswith(pref) for pref in _FLAT_DOCS_BLOCKLIST_PREFIXES)
    )
    return {
        "ok": len(offenders) == 0,
        "path": str(docs_dir),
        "offenders": offenders,
    }


def check_model_registry(
    registry_path: Path,
    hardware_dir: Path,
    repo_root: Path,
) -> dict[str, Any]:
    """Validate ``configs/models.yaml`` targets, licenses, and active DVC/weight pointers."""
    issues: list[str] = []
    if not registry_path.is_file():
        return {"ok": False, "issues": [f"Missing model registry: {registry_path}"], "profile_count": 0}
    if not hardware_dir.is_dir():
        return {"ok": False, "issues": [f"Missing hardware directory: {hardware_dir}"], "profile_count": 0}

    valid_targets: set[str] = set()
    for yf in sorted(hardware_dir.glob("*.yaml")):
        hw = yaml.safe_load(yf.read_text(encoding="utf-8")) or {}
        if isinstance(hw, dict) and hw.get("id"):
            valid_targets.add(str(hw["id"]))
        else:
            valid_targets.add(yf.stem)

    data = yaml.safe_load(registry_path.read_text(encoding="utf-8")) or {}
    profiles = data.get("profiles") if isinstance(data, dict) else None
    if not isinstance(profiles, dict) or not profiles:
        return {"ok": False, "issues": ["Registry 'profiles' must be a non-empty mapping."], "profile_count": 0}

    for name, entry in profiles.items():
        if not isinstance(entry, dict):
            issues.append(f"Profile {name!r} must be a mapping.")
            continue
        if not entry.get("license"):
            issues.append(f"Profile {name!r} is missing 'license'.")
        targets = entry.get("targets") or []
        if not targets:
            issues.append(f"Profile {name!r} has empty 'targets'.")
        for tgt in targets:
            if str(tgt) not in valid_targets:
                issues.append(f"Profile {name!r} references unknown hardware target {tgt!r}.")
        if str(entry.get("status", "")).lower() == "active":
            w_rel = entry.get("weights")
            dvc_rel = entry.get("weights_dvc")
            has_w = bool(w_rel and (repo_root / str(w_rel)).is_file())
            has_dvc = bool(dvc_rel and (repo_root / str(dvc_rel)).is_file())
            if not (has_w or has_dvc):
                issues.append(
                    f"Active profile {name!r} has neither weights ({w_rel!r}) nor DVC pointer ({dvc_rel!r})."
                )

    return {
        "ok": len(issues) == 0,
        "profile_count": len(profiles),
        "valid_targets": sorted(valid_targets),
        "issues": issues,
    }


def scan_local_bloat(
    repo_root: Path,
    recording_retention_days: int = 14,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Read-only scan for stray intermediate checkpoints, detect runs, redundant zips, and old recordings."""
    now = time.time() if now_ts is None else float(now_ts)
    cutoff = now - float(recording_retention_days) * 86400.0

    findings: list[dict[str, Any]] = []
    reclaimable_bytes = 0

    exp_dir = repo_root / "experiments"
    if exp_dir.is_dir():
        for ckpt in sorted(exp_dir.rglob("*.ckpt")):
            if ckpt.is_file():
                sz = ckpt.stat().st_size
                reclaimable_bytes += sz
                findings.append({"kind": "stray_ckpt", "path": str(ckpt.relative_to(repo_root)), "mb": round(sz / 1048576, 2)})
        detect_dir = exp_dir / "detect"
        if detect_dir.is_dir():
            sz = sum(p.stat().st_size for p in detect_dir.rglob("*") if p.is_file())
            reclaimable_bytes += sz
            findings.append({"kind": "nested_detect_dir", "path": "experiments/detect", "mb": round(sz / 1048576, 2)})
        live_dir = exp_dir / "live_recordings"
        if live_dir.is_dir():
            for sess in sorted(live_dir.glob("session_*")):
                if sess.is_dir() and sess.stat().st_mtime < cutoff:
                    sz = sum(p.stat().st_size for p in sess.rglob("*") if p.is_file())
                    reclaimable_bytes += sz
                    findings.append({"kind": "old_live_recording", "path": str(sess.relative_to(repo_root)), "mb": round(sz / 1048576, 2)})

    raw_dir = repo_root / "data" / "raw_datasets"
    if raw_dir.is_dir():
        for zpath in sorted(raw_dir.glob("*.zip")):
            extracted = raw_dir / zpath.stem
            if extracted.is_dir():
                sz = zpath.stat().st_size
                reclaimable_bytes += sz
                findings.append({"kind": "redundant_raw_zip", "path": str(zpath.relative_to(repo_root)), "mb": round(sz / 1048576, 2)})

    return {
        "finding_count": len(findings),
        "reclaimable_mb": round(reclaimable_bytes / 1048576, 2),
        "findings": findings,
    }


def run_hygiene_audit(
    repo_root: Path = REPO_ROOT,
    *,
    max_journal_lines: int = 300,
    recording_retention_days: int = 14,
) -> dict[str, Any]:
    """Run all tracked hygiene checks and read-only local bloat scan."""
    journal = check_journal_bloat(repo_root / "docs" / "JOURNAL.md", max_lines=max_journal_lines)
    docs_root = check_docs_root_hygiene(repo_root / "docs")
    registry = check_model_registry(
        repo_root / "configs" / "models.yaml",
        repo_root / "configs" / "hardware",
        repo_root,
    )
    bloat = scan_local_bloat(repo_root, recording_retention_days=recording_retention_days)
    return {
        "ok": bool(journal["ok"] and docs_root["ok"] and registry["ok"]),
        "journal": journal,
        "docs_root": docs_root,
        "model_registry": registry,
        "local_bloat": bloat,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Check repo hygiene, registry validity, and local bloat.")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT, help="Repository root path.")
    parser.add_argument("--max-journal-lines", type=int, default=300, help="Max allowed lines in docs/JOURNAL.md.")
    parser.add_argument("--check", action="store_true", help="Exit non-zero if tracked hygiene checks fail.")
    parser.add_argument("--strict-disk", action="store_true", help="Also fail if local disk bloat is found.")
    parser.add_argument("--json", action="store_true", help="Print JSON output.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    report = run_hygiene_audit(args.repo_root, max_journal_lines=args.max_journal_lines)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"Journal:  {'OK' if report['journal']['ok'] else 'FAIL'} ({report['journal']['lines']}/{report['journal']['max_lines']} lines)")
        print(f"DocsRoot: {'OK' if report['docs_root']['ok'] else 'FAIL'} (offenders={report['docs_root']['offenders']})")
        print(f"Registry: {'OK' if report['model_registry']['ok'] else 'FAIL'} (profiles={report['model_registry']['profile_count']}, issues={report['model_registry']['issues']})")
        print(f"DiskScan: {report['local_bloat']['finding_count']} advisory finding(s), ~{report['local_bloat']['reclaimable_mb']:.1f} MB reclaimable")
        for f in report["local_bloat"]["findings"]:
            print(f"  - [{f['kind']}] {f['path']} ({f['mb']:.1f} MB)")

    if args.check:
        if not report["ok"]:
            return 1
        if args.strict_disk and report["local_bloat"]["finding_count"] > 0:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
