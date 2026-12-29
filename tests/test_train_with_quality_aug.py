"""Unit tests for scripts/train_with_quality_aug.py."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import albumentations as A
import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.train_with_quality_aug import (
    DEFAULT_PROJECT_DIR,
    VALID_AUG_PRESETS,
    build_arg_parser,
    build_quality_augmentations,
    build_train_kwargs,
    main,
)


def _make_synthetic_rgb(height: int = 128, width: int = 128) -> np.ndarray:
    """Create a deterministic textured RGB uint8 image."""
    yy, xx = np.mgrid[0:height, 0:width]
    r = ((xx * 2 + yy) % 256).astype(np.uint8)
    g = ((yy * 3 + 40) % 256).astype(np.uint8)
    b = (((xx ^ yy) * 4) % 256).astype(np.uint8)
    return np.stack([r, g, b], axis=-1)


class TestBuildQualityAugmentations:
    def test_valid_presets_counts(self) -> None:
        assert VALID_AUG_PRESETS == ("edge_robust", "light", "none")
        assert len(build_quality_augmentations("edge_robust")) == 10
        assert len(build_quality_augmentations("light")) == 5
        assert build_quality_augmentations("none") == []

    def test_unknown_preset_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown aug_preset"):
            build_quality_augmentations("heavy_unknown")

    @pytest.mark.parametrize("preset", ["edge_robust", "light"])
    def test_albumentations_compose_execution_preserves_shape_dtype(self, preset: str) -> None:
        img = _make_synthetic_rgb(128, 128)
        transforms = build_quality_augmentations(preset)
        forced = []
        for transform in transforms:
            t_copy = copy.deepcopy(transform)
            t_copy.p = 1.0
            # Run each transform individually to ensure none fail on 128x128 RGB uint8
            single_out = A.Compose([t_copy])(image=img)["image"]
            assert single_out.shape == img.shape
            assert single_out.dtype == np.uint8
            assert not np.isnan(single_out).any()
            forced.append(t_copy)

        composed_out = A.Compose(forced)(image=img)["image"]
        assert composed_out.shape == (128, 128, 3)
        assert composed_out.dtype == np.uint8
        assert not np.isnan(composed_out).any()


class TestBuildTrainKwargs:
    def _parse(self, extra: list[str] | None = None):
        parser = build_arg_parser()
        base = [
            "--model",
            "/Volumes/T7/hobbies/litter-edge-ml/models/yolo26n.pt",
            "--data",
            "/Volumes/T7/hobbies/litter-edge-ml/data/dataset.yaml",
            "--name",
            "exp_test_aug",
        ]
        if extra:
            base.extend(extra)
        return parser.parse_args(base)

    def test_valid_defaults_and_augmentations_populated(self) -> None:
        args = self._parse()
        kwargs = build_train_kwargs(args)
        assert kwargs["project"] == DEFAULT_PROJECT_DIR
        assert kwargs["name"] == "exp_test_aug"
        assert kwargs["exist_ok"] is True
        assert kwargs["deterministic"] is True
        assert kwargs["plots"] is True
        assert kwargs["optimizer"] == "AdamW"
        assert kwargs["lr0"] == pytest.approx(0.0003)
        assert kwargs["cos_lr"] is True
        assert len(kwargs["augmentations"]) == 10

    def test_none_preset_omits_augmentations_key(self) -> None:
        args = self._parse(["--aug-preset", "none", "--no-cos-lr"])
        kwargs = build_train_kwargs(args)
        assert "augmentations" not in kwargs
        assert kwargs["cos_lr"] is False

    def test_relative_project_raises(self) -> None:
        args = self._parse(["--project", "relative/experiments"])
        with pytest.raises(ValueError, match="absolute"):
            build_train_kwargs(args)

    @pytest.mark.parametrize(
        "flag,val,match",
        [
            ("--imgsz", "16", "imgsz"),
            ("--epochs", "0", "epochs"),
            ("--batch", "0", "batch"),
            ("--multi-scale", "-0.1", "multi-scale"),
            ("--multi-scale", "0.95", "multi-scale"),
        ],
    )
    def test_invalid_hyperparams_raise(self, flag: str, val: str, match: str) -> None:
        args = self._parse([flag, val])
        with pytest.raises(ValueError, match=match):
            build_train_kwargs(args)

    def test_invalid_aug_preset_in_namespace_raises(self) -> None:
        args = self._parse()
        args.aug_preset = "invalid"
        with pytest.raises(ValueError, match="aug-preset"):
            build_train_kwargs(args)


class TestCliDryRun:
    def test_main_dry_run_returns_zero(self, capsys: pytest.CaptureFixture[str]) -> None:
        rc = main(
            [
                "--model",
                "/Volumes/T7/hobbies/litter-edge-ml/models/yolo26n.pt",
                "--data",
                "/Volumes/T7/hobbies/litter-edge-ml/data/dataset.yaml",
                "--name",
                "dry_run_smoke",
                "--aug-preset",
                "light",
                "--dry-run",
            ]
        )
        assert rc == 0
        out = capsys.readouterr().out
        assert "[DRY-RUN]" in out
        assert "augmentations=5" in out
