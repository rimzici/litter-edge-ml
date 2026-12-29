"""Unit tests for scripts/eval_quality_stress.py."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.eval_quality_stress import (
    DEGRADATION_PROFILES,
    apply_degradation_profile,
    compute_hard_negative_fppi,
    evaluate_profile,
    format_markdown_report,
    load_yolo_test_split,
    main as eval_stress_main,
    sample_stratified_by_source,
)


def _make_textured_pil(width: int = 720, height: int = 540) -> Image.Image:
    """Create a deterministic high-frequency synthetic RGB image (>480p)."""
    yy, xx = np.mgrid[0:height, 0:width]
    r = ((xx * 3 + yy * 2) % 256).astype(np.uint8)
    g = ((xx + yy * 5 + 30) % 256).astype(np.uint8)
    b = (((xx // 4) * 17 + (yy // 4) * 23) % 256).astype(np.uint8)
    arr = np.stack([r, g, b], axis=-1)
    return Image.fromarray(arr, mode="RGB")


class TestApplyDegradationProfile:
    @pytest.mark.parametrize("profile", DEGRADATION_PROFILES)
    def test_preserves_size_rgb_mode_and_does_not_mutate(self, profile: str) -> None:
        src = _make_textured_pil(720, 540)
        before_bytes = src.tobytes()

        out = apply_degradation_profile(src, profile=profile, seed=42)
        assert out.size == (720, 540)
        assert out.mode == "RGB"
        assert src.tobytes() == before_bytes
        assert out is not src

    @pytest.mark.parametrize("profile", DEGRADATION_PROFILES)
    def test_identical_seed_produces_byte_identical_output(self, profile: str) -> None:
        src = _make_textured_pil(640, 520)
        out_a = apply_degradation_profile(src, profile=profile, seed=123)
        out_b = apply_degradation_profile(src, profile=profile, seed=123)
        assert out_a.tobytes() == out_b.tobytes()

    @pytest.mark.parametrize(
        "profile",
        ["compressed_480p", "motion_blur", "low_light_ir", "combined_worst"],
    )
    def test_degraded_profiles_differ_from_clean(self, profile: str) -> None:
        src = _make_textured_pil(720, 540)
        clean = apply_degradation_profile(src, profile="clean", seed=42)
        degraded = apply_degradation_profile(src, profile=profile, seed=42)
        diff = np.abs(
            np.asarray(clean, dtype=np.float32) - np.asarray(degraded, dtype=np.float32)
        )
        assert float(diff.mean()) > 0.0

    def test_low_light_ir_is_grayscale_rgb_and_seed_sensitive(self) -> None:
        src = _make_textured_pil(320, 240)
        out1 = apply_degradation_profile(src, profile="low_light_ir", seed=1)
        out2 = apply_degradation_profile(src, profile="low_light_ir", seed=2)
        arr1 = np.asarray(out1)
        assert np.array_equal(arr1[:, :, 0], arr1[:, :, 1])
        assert np.array_equal(arr1[:, :, 1], arr1[:, :, 2])
        assert out1.tobytes() != out2.tobytes()

    def test_non_rgb_input_converts_to_rgb(self) -> None:
        rgba = _make_textured_pil(200, 160).convert("RGBA")
        out = apply_degradation_profile(rgba, profile="clean")
        assert out.mode == "RGB"
        assert out.size == (200, 160)

    def test_invalid_profile_raises(self) -> None:
        src = _make_textured_pil(120, 120)
        with pytest.raises(ValueError, match="Unknown degradation profile"):
            apply_degradation_profile(src, profile="rain_storm_99")


class TestComputeHardNegativeFppi:
    def test_positive_and_negative_cases(self) -> None:
        gt_by_img = {
            "has_litter": [(2, 10.0, 10.0, 30.0, 30.0)],
            "neg_clean": [(0, 10.0, 10.0, 50.0, 100.0)],
            "neg_with_fp": [],
        }
        preds_by_img = {
            # Litter GT present -> ignored for hard-negative FPPI
            "has_litter": [(2, 100.0, 100.0, 120.0, 120.0, 0.90)],
            # Zero litter GT, but only a person pred + below-threshold litter pred
            "neg_clean": [
                (0, 10.0, 10.0, 50.0, 100.0, 0.95),
                (2, 5.0, 5.0, 15.0, 15.0, 0.24),
            ],
            # Zero litter GT, 2 litter FPs >= 0.25
            "neg_with_fp": [
                (2, 10.0, 10.0, 20.0, 20.0, 0.30),
                (2, 40.0, 40.0, 60.0, 60.0, 0.80),
            ],
        }
        stats = compute_hard_negative_fppi(
            gt_by_img, preds_by_img, target_cls=2, conf_thresh=0.25
        )
        assert stats["zero_gt_images"] == 2
        assert stats["total_fp"] == 2
        assert stats["fppi"] == pytest.approx(1.0)

    def test_zero_negative_images_edge_case(self) -> None:
        gt_by_img = {
            "img1": [(2, 0.0, 0.0, 20.0, 20.0)],
            "img2": [(2, 5.0, 5.0, 25.0, 25.0)],
        }
        preds_by_img = {
            "img1": [(2, 0.0, 0.0, 20.0, 20.0, 0.9)],
            "img2": [],
        }
        stats = compute_hard_negative_fppi(gt_by_img, preds_by_img, target_cls=2)
        assert stats == {"zero_gt_images": 0, "total_fp": 0, "fppi": 0.0}


class TestLoadYoloTestSplit:
    def _create_sample_dataset(self, root: Path) -> None:
        img_dir = root / "images" / "test"
        lbl_dir = root / "labels" / "test"
        img_dir.mkdir(parents=True)
        lbl_dir.mkdir(parents=True)

        Image.new("RGB", (200, 100), color=(10, 20, 30)).save(img_dir / "a_img.jpg")
        (lbl_dir / "a_img.txt").write_text(
            "2 0.5 0.5 0.1 0.2\n0 0.25 0.5 0.2 0.6\n",
            encoding="utf-8",
        )
        # Negative image with no label file
        Image.new("RGB", (100, 100), color=(40, 50, 60)).save(img_dir / "b_neg.png")

    def test_load_from_directory(self, tmp_path: Path) -> None:
        self._create_sample_dataset(tmp_path)
        samples = load_yolo_test_split(tmp_path, split="test")
        assert len(samples) == 2

        id0, _p0, boxes0, w0, h0 = samples[0]
        assert id0 == "a_img"
        assert (w0, h0) == (200, 100)
        assert len(boxes0) == 2
        assert boxes0[0] == pytest.approx((2, 90.0, 40.0, 110.0, 60.0))

        id1, _p1, boxes1, w1, h1 = samples[1]
        assert id1 == "b_neg"
        assert (w1, h1) == (100, 100)
        assert boxes1 == []

    def test_load_from_yaml(self, tmp_path: Path) -> None:
        self._create_sample_dataset(tmp_path)
        yaml_path = tmp_path / "dataset.yaml"
        yaml_path.write_text(
            f"path: {tmp_path}\ntest: images/test\nnames:\n  0: person\n  1: vehicle\n  2: litter\n",
            encoding="utf-8",
        )
        samples = load_yolo_test_split(yaml_path, split="test")
        assert [s[0] for s in samples] == ["a_img", "b_neg"]

    def test_exif_transpose_dimensions(self, tmp_path: Path) -> None:
        img_dir = tmp_path / "images" / "test"
        lbl_dir = tmp_path / "labels" / "test"
        img_dir.mkdir(parents=True)
        lbl_dir.mkdir(parents=True)

        im = Image.new("RGB", (200, 100), color=(0, 0, 0))
        exif = im.getexif()
        exif[0x0112] = 6  # Rotate 90 CW -> transposed size (100, 200)
        im.save(img_dir / "rot.jpg", exif=exif)
        (lbl_dir / "rot.txt").write_text("2 0.5 0.5 0.2 0.1\n", encoding="utf-8")

        samples = load_yolo_test_split(tmp_path, split="test")
        assert len(samples) == 1
        _id, _p, boxes, w, h = samples[0]
        assert (w, h) == (100, 200)
        assert boxes[0] == pytest.approx((2, 40.0, 90.0, 60.0, 110.0))

    def test_missing_split_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_yolo_test_split(tmp_path, split="test")


class _FakeBoxes:
    def __init__(self, dets: list[tuple[int, float, float, float, float, float]]) -> None:
        self._n = len(dets)
        self.xyxy = np.array([[d[1], d[2], d[3], d[4]] for d in dets], dtype=np.float32)
        self.conf = np.array([d[5] for d in dets], dtype=np.float32)
        self.cls = np.array([d[0] for d in dets], dtype=np.float32)

    def __len__(self) -> int:
        return self._n


class _FakeResult:
    def __init__(self, dets: list[tuple[int, float, float, float, float, float]]) -> None:
        self.boxes = _FakeBoxes(dets)


class _MockYOLO:
    def __init__(self, preds_per_call: list[list[tuple[int, float, float, float, float, float]]]) -> None:
        self._preds = preds_per_call
        self._cursor = 0
        self.calls: list[dict[str, Any]] = []

    def predict(
        self,
        images: list[Image.Image],
        imgsz: int = 640,
        conf: float = 0.001,
        device: str = "mps",
        verbose: bool = False,
    ) -> list[_FakeResult]:
        self.calls.append(
            {"count": len(images), "imgsz": imgsz, "conf": conf, "device": device}
        )
        results: list[_FakeResult] = []
        for _ in images:
            dets = self._preds[self._cursor] if self._cursor < len(self._preds) else []
            self._cursor += 1
            results.append(_FakeResult(dets))
        return results


class TestEvaluateProfileAndReport:
    def test_evaluate_profile_end_to_end_and_report(self, tmp_path: Path) -> None:
        img_dir = tmp_path / "images" / "test"
        lbl_dir = tmp_path / "labels" / "test"
        img_dir.mkdir(parents=True)
        lbl_dir.mkdir(parents=True)

        # Img 0: 640x640 with 1 small litter box (20x20 -> area 400 < 1024) + 1 person box
        _make_textured_pil(640, 640).save(img_dir / "img0.jpg")
        (lbl_dir / "img0.txt").write_text(
            "2 0.5 0.5 0.03125 0.03125\n0 0.25 0.25 0.2 0.2\n",
            encoding="utf-8",
        )
        # Img 1: 640x640 with 1 vehicle box
        _make_textured_pil(640, 640).save(img_dir / "img1.jpg")
        (lbl_dir / "img1.txt").write_text("1 0.5 0.5 0.3 0.3\n", encoding="utf-8")
        # Img 2: 640x640 zero-litter hard negative
        _make_textured_pil(640, 640).save(img_dir / "img2.jpg")
        (lbl_dir / "img2.txt").write_text("", encoding="utf-8")

        samples = load_yolo_test_split(tmp_path, split="test")
        mock_model = _MockYOLO(
            preds_per_call=[
                [
                    (2, 310.0, 310.0, 330.0, 330.0, 0.90),
                    (0, 96.0, 96.0, 224.0, 224.0, 0.85),
                ],
                [(1, 224.0, 224.0, 416.0, 416.0, 0.88)],
                [(2, 10.0, 10.0, 30.0, 30.0, 0.40)],  # 1 FP on hard negative img2
            ]
        )

        res = evaluate_profile(
            model=mock_model,
            samples=samples,
            profile="motion_blur",
            imgsz=640,
            conf=0.001,
            eval_conf=0.25,
            device="cpu",
            seed=42,
            batch_size=2,
        )

        assert [c["count"] for c in mock_model.calls] == [2, 1]
        assert res["profile"] == "motion_blur"
        assert res["num_images"] == 3
        assert res["per_class"]["person"]["AP50"] == pytest.approx(1.0)
        assert res["per_class"]["vehicle"]["AP50"] == pytest.approx(1.0)
        assert res["per_class"]["litter"]["AP50"] == pytest.approx(1.0)
        assert res["per_class"]["litter"]["precision"] == pytest.approx(0.5)
        assert res["per_class"]["litter"]["recall"] == pytest.approx(1.0)
        assert res["mAP50_all"] == pytest.approx(1.0)
        assert res["litter_small_recall"] == pytest.approx(1.0)
        # img1 and img2 both have 0 litter GT -> 2 zero-GT images, 1 FP -> 0.5 FPPI
        assert res["hard_neg_fppi"] == pytest.approx(0.5)
        assert res["elapsed_ms"] >= 0.0

        md = format_markdown_report(
            {
                "model": "mock.pt",
                "data": str(tmp_path),
                "split": "test",
                "imgsz": 640,
                "conf": 0.001,
                "eval_conf": 0.25,
                "profiles": {"motion_blur": res},
            }
        )
        assert "# Quality Stress Evaluation Report" in md
        assert "| motion_blur | 3 | 1.000 |" in md
        assert "Hard-Neg FPPI" in md


class TestSampleStratifiedBySource:
    @staticmethod
    def _make_samples() -> list[tuple[str, Path, list[tuple[int, float, float, float, float]], int, int]]:
        samples = []
        for idx in range(5):
            samples.append((f"bdd100k_hf_clip{idx}__0000{idx}", Path(f"bdd100k_hf_clip{idx}__0000{idx}.jpg"), [], 640, 480))
        for idx in range(5):
            samples.append((f"plitterstreet_ATT1_{idx}", Path(f"plitterstreet_ATT1_{idx}.jpg"), [(2, 10.0, 10.0, 20.0, 20.0)], 640, 480))
        for idx in range(5):
            samples.append((f"taco_kaggle_{idx}", Path(f"taco_kaggle_{idx}.jpg"), [(2, 5.0, 5.0, 15.0, 15.0)], 640, 480))
        return samples

    def test_balanced_multi_source_round_robin_and_determinism(self) -> None:
        samples = self._make_samples()
        chosen_a = sample_stratified_by_source(samples, max_images=6, seed=42)
        chosen_b = sample_stratified_by_source(samples, max_images=6, seed=42)
        assert chosen_a == chosen_b
        assert len(chosen_a) == 6

        counts = {"bdd100k_hf": 0, "plitterstreet": 0, "taco_kaggle": 0}
        for img_id, *_ in chosen_a:
            for k in counts:
                if img_id.startswith(k):
                    counts[k] += 1
        assert counts == {"bdd100k_hf": 2, "plitterstreet": 2, "taco_kaggle": 2}

    def test_different_seed_changes_within_source_order(self) -> None:
        samples = self._make_samples()
        chosen_42 = [s[0] for s in sample_stratified_by_source(samples, max_images=6, seed=42)]
        chosen_99 = [s[0] for s in sample_stratified_by_source(samples, max_images=6, seed=99)]
        assert chosen_42 != chosen_99

    def test_edge_cases_zero_negative_and_ge_len(self) -> None:
        samples = self._make_samples()
        assert sample_stratified_by_source(samples, max_images=0, seed=42) == []
        assert sample_stratified_by_source(samples, max_images=-5, seed=42) == []
        all_out = sample_stratified_by_source(samples, max_images=len(samples), seed=42)
        assert all_out == samples
        over_out = sample_stratified_by_source(samples, max_images=len(samples) + 10, seed=42)
        assert over_out == samples

    def test_uneven_source_buckets_fill_remaining(self) -> None:
        samples = [
            ("uavvaste_hf_001", Path("uavvaste_hf_001.jpg"), [], 100, 100),
            ("visdrone_det_001", Path("visdrone_det_001.jpg"), [], 100, 100),
            ("visdrone_det_002", Path("visdrone_det_002.jpg"), [], 100, 100),
            ("visdrone_det_003", Path("visdrone_det_003.jpg"), [], 100, 100),
            ("visdrone_det_004", Path("visdrone_det_004.jpg"), [], 100, 100),
        ]
        chosen = sample_stratified_by_source(samples, max_images=4, seed=7)
        ids = [s[0] for s in chosen]
        assert len(ids) == 4
        assert sum(1 for i in ids if i.startswith("uavvaste_hf")) == 1
        assert sum(1 for i in ids if i.startswith("visdrone_det")) == 3

    def test_main_wires_stratified_sampling_for_max_images(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        img_dir = tmp_path / "images" / "test"
        lbl_dir = tmp_path / "labels" / "test"
        img_dir.mkdir(parents=True)
        lbl_dir.mkdir(parents=True)

        for idx in range(3):
            _make_textured_pil(128, 128).save(img_dir / f"bdd100k_hf_clip{idx}__000{idx}.jpg")
            (lbl_dir / f"bdd100k_hf_clip{idx}__000{idx}.txt").write_text("", encoding="utf-8")
            _make_textured_pil(128, 128).save(img_dir / f"taco_kaggle_{idx}.jpg")
            (lbl_dir / f"taco_kaggle_{idx}.txt").write_text("2 0.5 0.5 0.2 0.2\n", encoding="utf-8")

        fake_ultralytics = types.ModuleType("ultralytics")
        fake_ultralytics.YOLO = lambda _weights: _MockYOLO([[] for _ in range(10)])  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "ultralytics", fake_ultralytics)

        json_out = tmp_path / "report.json"
        rc = eval_stress_main(
            [
                "--model",
                "mock.pt",
                "--data",
                str(tmp_path),
                "--profiles",
                "clean",
                "--max-images",
                "4",
                "--device",
                "cpu",
                "--json-out",
                str(json_out),
            ]
        )
        assert rc == 0
        payload = json.loads(json_out.read_text(encoding="utf-8"))
        assert payload["num_images"] == 4
        # Without stratified sampling, clean litter recall would be 0.0 (only bdd100k_hf_*)
        # With stratified sampling, 2 taco_kaggle images are included (2 GT litter boxes)
        assert payload["profiles"]["clean"]["per_class"]["litter"]["fn"] == 2.0
