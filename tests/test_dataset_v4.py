from __future__ import annotations

import json
from pathlib import Path
import sys

from PIL import Image
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_dataset_v2 import V2Record, _build_record_from_image  # noqa: E402
from scripts.build_dataset_v4 import (  # noqa: E402
    BDD100K_PV_MAP,
    SOURCE_PRIORITY_V4,
    build_teacher_cache_key,
    extract_bdd100k_clip_key,
    generate_native_train_crops,
    load_bdd100k_source,
    load_plastopol_source,
    load_plitterstreet_capped,
    load_teacher_cache,
    main as build_v4_main,
    run_cached_teacher_autolabel,
    save_teacher_cache,
    select_hard_negatives,
    verify_no_leakage_v4,
)


def _write_rgb_jpg(path: Path, size: tuple[int, int] = (64, 64), color: tuple[int, int, int] = (120, 140, 160)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color)
    try:
        img.save(path, format="JPEG", quality=90)
    finally:
        img.close()
    return path


def _make_v4_record(
    record_id: str,
    source: str,
    sha256: str | None = None,
    dhash: int = 0,
    boxes: list[tuple[int, float, float, float, float]] | None = None,
    base_stem: str | None = None,
    clip_key: str = "",
    group_id: str = "",
    image_path: str | None = None,
    width: int = 1280,
    height: int = 720,
) -> V2Record:
    b = list(boxes) if boxes is not None else []
    return V2Record(
        record_id=record_id,
        source=source,
        image_path=image_path or f"/tmp/{source}/{record_id}.jpg",
        sha256=sha256 or f"sha_{record_id}",
        dhash=dhash,
        boxes=b,
        base_stem=record_id if base_stem is None else base_stem,
        clip_key=clip_key,
        width=width,
        height=height,
        group_id=group_id or f"{source}_{record_id}",
        has_litter=any(x[0] == 2 for x in b),
        has_pv=any(x[0] in (0, 1) for x in b),
    )


class TestConstantsAndClipKey:
    def test_source_priority_and_bdd_map(self) -> None:
        assert SOURCE_PRIORITY_V4.index("uavvaste_hf") < SOURCE_PRIORITY_V4.index("plitterstreet")
        assert SOURCE_PRIORITY_V4.index("plastopol") < SOURCE_PRIORITY_V4.index("bdd100k_hf")
        assert SOURCE_PRIORITY_V4.index("garbage_detection_6cls") < SOURCE_PRIORITY_V4.index("bdd100k_hf")
        assert SOURCE_PRIORITY_V4[-1] == "uci_no_garbage"
        assert BDD100K_PV_MAP == {0: 0, 1: 1, 2: 1, 3: 1}

    @pytest.mark.parametrize(
        ("stem", "expected"),
        [
            ("clip123__frame_0001", "clip123"),
            ("ClipABC__sub__0042", "clipabc"),
            ("SINGLECLIP", "singleclip"),
            ("  Mixed_Case__01  ", "mixed_case"),
        ],
    )
    def test_extract_bdd100k_clip_key(self, stem: str, expected: str) -> None:
        assert extract_bdd100k_clip_key(stem) == expected


class TestLoadBdd100kSource:
    def test_missing_root_returns_empty(self, tmp_path: Path) -> None:
        assert load_bdd100k_source(tmp_path / "does_not_exist") == []

    def test_maps_classes_ignores_unknown_and_caps_per_clip(self, tmp_path: Path) -> None:
        # Clip A has 5 frames across train; Clip B has 4 frames in val
        for i in range(5):
            stem = f"ClipA__f{i:03d}"
            _write_rgb_jpg(tmp_path / "train" / "images" / f"{stem}.jpg", color=(10 + i * 20, 40, 80))
            (tmp_path / "train" / "labels").mkdir(parents=True, exist_ok=True)
            (tmp_path / "train" / "labels" / f"{stem}.txt").write_text(
                "0 0.2 0.3 0.1 0.2\n"
                "1 0.5 0.5 0.2 0.2\n"
                "2 0.6 0.6 0.2 0.2\n"
                "3 0.8 0.4 0.1 0.1\n"
                "9 0.5 0.5 0.3 0.3\n"
                "1 1.5 0.5 0.2 0.2\n",
                encoding="utf-8",
            )

        for i in range(4):
            stem = f"ClipB__f{i:03d}"
            _write_rgb_jpg(tmp_path / "val" / "images" / f"{stem}.jpg", color=(200, 20 + i * 30, 50))
            (tmp_path / "val" / "labels").mkdir(parents=True, exist_ok=True)
            (tmp_path / "val" / "labels" / f"{stem}.txt").write_text(
                "2 0.4 0.5 0.2 0.2\n", encoding="utf-8"
            )

        # Unpaired image without label should be skipped
        _write_rgb_jpg(tmp_path / "train" / "images" / "ClipC__orphan.jpg")

        recs = load_bdd100k_source(tmp_path, max_images=4, seed=42, max_per_clip=2)
        assert len(recs) == 4
        clip_counts: dict[str, int] = {}
        for r in recs:
            assert r.source == "bdd100k_hf"
            assert r.group_id == f"bdd100k_hf:{r.clip_key}"
            assert getattr(r, "needs_autolabel", None) is False
            clip_counts[r.clip_key] = clip_counts.get(r.clip_key, 0) + 1
            if r.clip_key == "clipa":
                classes = [b[0] for b in r.boxes]
                assert classes == [0, 1, 1, 1]
            else:
                assert [b[0] for b in r.boxes] == [1]

        assert clip_counts == {"clipa": 2, "clipb": 2}


class TestTeacherCacheAndAutolabel:
    def test_cache_key_roundtrip_miss_and_corrupt(self, tmp_path: Path) -> None:
        k1 = build_teacher_cache_key("ABC123", "yolo26x.pt", 960, 0.3500001)
        k2 = build_teacher_cache_key("abc123", "yolo26x.pt", 960, 0.35)
        k3 = build_teacher_cache_key("abc123", "yolo26x.pt", 640, 0.35)
        assert k1 == k2
        assert k1 != k3

        assert load_teacher_cache(tmp_path, k1) is None

        boxes = [(0, 0.2, 0.3, 0.1, 0.2), (1, 0.7, 0.6, 0.3, 0.2)]
        saved = save_teacher_cache(tmp_path, k1, boxes)
        assert saved.is_file()
        assert load_teacher_cache(tmp_path, k1) == boxes

        # Corrupt JSON returns None
        saved.write_text("{not-json", encoding="utf-8")
        assert load_teacher_cache(tmp_path, k1) is None

        # Invalid box schema returns None
        saved.write_text(json.dumps([[9, 0.5, 0.5, 0.1, 0.1]]), encoding="utf-8")
        assert load_teacher_cache(tmp_path, k1) is None

    def test_run_cached_teacher_autolabel_miss_then_hit(self, tmp_path: Path) -> None:
        img1 = _write_rgb_jpg(tmp_path / "imgs" / "litter1.jpg", size=(100, 100), color=(30, 60, 90))
        img2 = _write_rgb_jpg(tmp_path / "imgs" / "bdd1.jpg", size=(100, 100), color=(90, 60, 30))

        rec_litter = _build_record_from_image(
            img_path=img1,
            source="taco_kaggle",
            record_id="taco_0001",
            boxes=[(2, 0.5, 0.5, 0.2, 0.2)],
        )
        rec_bdd = _build_record_from_image(
            img_path=img2,
            source="bdd100k_hf",
            record_id="bdd_0001",
            boxes=[],
        )

        calls: list[list[Path]] = []

        def fake_predictor(paths: list[Path], imgsz: int, conf: float, device: str):
            calls.append(paths)
            # First box overlaps GT litter heavily (IoU=1.0 -> dropped)
            # Second & third are duplicate cars (IoU > 0.65 -> 1 dropped via NMS)
            # Fourth is valid person -> kept
            return [
                [
                    (1, 0.50, 0.50, 0.20, 0.20),
                    (1, 0.20, 0.20, 0.15, 0.15),
                    (1, 0.21, 0.20, 0.15, 0.15),
                    (0, 0.80, 0.70, 0.10, 0.20),
                ]
            ]

        cache_dir = tmp_path / "cache"
        model_path = tmp_path / "yolo26x.pt"

        stats1 = run_cached_teacher_autolabel(
            [rec_litter, rec_bdd],
            model_path=model_path,
            cache_dir=cache_dir,
            imgsz=960,
            conf=0.35,
            predictor_fn=fake_predictor,
        )
        assert len(calls) == 1
        assert stats1["targeted_records"] == 1
        assert stats1["skipped_records"] == 1
        assert stats1["cache_misses"] == 1
        assert stats1["cache_hits"] == 0
        assert stats1["dropped_litter_overlap"] == 1
        assert stats1["dropped_nms"] == 1
        assert stats1["kept_vehicle"] == 1
        assert stats1["kept_person"] == 1
        assert rec_litter.has_pv is True
        assert sorted(b[0] for b in rec_litter.boxes) == [0, 1, 2]

        # Reset record boxes to litter-only and re-run: must hit cache with 0 predictor calls
        rec_litter_2 = _build_record_from_image(
            img_path=img1,
            source="taco_kaggle",
            record_id="taco_0001",
            boxes=[(2, 0.5, 0.5, 0.2, 0.2)],
        )
        rec_litter_2.needs_autolabel = True  # type: ignore[attr-defined]

        def fail_if_called(*_args, **_kwargs):
            raise AssertionError("Predictor should not be called on cache hit!")

        stats2 = run_cached_teacher_autolabel(
            [rec_litter_2],
            model_path=model_path,
            cache_dir=cache_dir,
            imgsz=960,
            conf=0.35,
            predictor_fn=fail_if_called,
        )
        assert stats2["cache_hits"] == 1
        assert stats2["cache_misses"] == 0
        assert stats2["kept_vehicle"] == 1
        assert stats2["kept_person"] == 1


class TestPlitterCappedAndPlastopol:
    def test_load_plitterstreet_capped_clip_round_robin(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        mock_records = []
        for clip_idx in range(3):
            for frame_idx in range(5):
                mock_records.append(
                    _make_v4_record(
                        record_id=f"pl_{clip_idx}_{frame_idx}",
                        source="plitterstreet",
                        clip_key=f"clip_{clip_idx}",
                        image_path=f"/tmp/clip_{clip_idx}_{frame_idx:03d}.jpg",
                        boxes=[(2, 0.5, 0.5, 0.1, 0.1)],
                    )
                )

        monkeypatch.setattr(
            "scripts.build_dataset_v4._load_plitterstreet",
            lambda _raw_dir, cap, seed: (list(mock_records), {"loaded_raw": len(mock_records)}),
        )

        capped = load_plitterstreet_capped(tmp_path, max_images=6, seed=42)
        assert len(capped) == 6
        per_clip: dict[str, int] = {}
        for r in capped:
            per_clip[r.clip_key] = per_clip.get(r.clip_key, 0) + 1
        assert per_clip == {"clip_0": 2, "clip_1": 2, "clip_2": 2}

    def test_load_plastopol_source_missing_and_yolo(self, tmp_path: Path) -> None:
        assert load_plastopol_source(tmp_path / "missing_plastopol") == []

        root = tmp_path / "plastopol"
        img_path = _write_rgb_jpg(root / "images" / "sample_01.jpg", size=(100, 100))
        (root / "labels").mkdir(parents=True, exist_ok=True)
        (root / "labels" / "sample_01.txt").write_text(
            "0 0.5 0.5 0.2 0.2\n4 0.2 0.2 0.1 0.1\n", encoding="utf-8"
        )
        assert img_path.is_file()

        recs = load_plastopol_source(root)
        assert len(recs) == 1
        assert recs[0].source == "plastopol"
        assert all(b[0] == 2 for b in recs[0].boxes)

    def test_load_plastopol_source_coco(self, tmp_path: Path) -> None:
        root = tmp_path / "plastopol_coco"
        _write_rgb_jpg(root / "extracted" / "images" / "101.jpg", size=(200, 100))
        ann_dir = root / "extracted" / "annotations" / "annotations"
        ann_dir.mkdir(parents=True, exist_ok=True)
        coco = {
            "images": [{"id": 1, "file_name": "101.jpg", "width": 200, "height": 100}],
            "categories": [{"id": 1, "name": "Trash", "supercategory": "Trash"}],
            "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [20, 10, 40, 20]}],
        }
        (ann_dir / "full_plastopol.json").write_text(json.dumps(coco), encoding="utf-8")

        recs = load_plastopol_source(root)
        assert len(recs) == 1
        assert recs[0].source == "plastopol"
        assert len(recs[0].boxes) == 1
        assert recs[0].boxes[0][0] == 2


class TestHardNegatives:
    def test_select_hard_negatives_filtering_and_priority(self) -> None:
        cands = [
            _make_v4_record("has_lit", "uci_no_garbage", boxes=[(2, 0.5, 0.5, 0.1, 0.1)]),
            _make_v4_record("contam", "uci_no_garbage", boxes=[]),
            _make_v4_record("hard_mid", "uci_no_garbage", boxes=[]),
            _make_v4_record("hard_top", "uci_no_garbage", boxes=[]),
            _make_v4_record("clean_low", "uci_no_garbage", boxes=[]),
            _make_v4_record("clean_unscored", "uci_no_garbage", boxes=[]),
        ]
        scores = {
            "has_lit": 0.40,
            "contam": 0.55,
            "hard_mid": 0.30,
            "hard_top": 0.50,
            "clean_low": 0.10,
        }

        selected, stats = select_hard_negatives(
            cands, fp_scores_by_id=scores, target_count=3, fp_low=0.25, fp_high=0.55
        )
        assert [r.record_id for r in selected] == ["hard_top", "hard_mid", "clean_low"]
        assert stats["skipped_has_litter"] == 1
        assert stats["dropped_contaminated"] == 1
        assert stats["selected_hard_neg"] == 2
        assert stats["selected_clean_neg"] == 1
        assert stats["selected_total"] == 3

        empty_sel, empty_stats = select_hard_negatives(cands, scores, target_count=0)
        assert empty_sel == []
        assert empty_stats["selected_total"] == 0


class TestNativeTrainCrops:
    def test_generate_native_train_crops_filters_and_clips(self, tmp_path: Path) -> None:
        hi_path = _write_rgb_jpg(tmp_path / "raw" / "hi.jpg", size=(1600, 1400), color=(40, 120, 40))
        lo_path = _write_rgb_jpg(tmp_path / "raw" / "lo.jpg", size=(800, 800), color=(40, 40, 120))

        # High-res image with:
        # 1) small litter at center (0.5, 0.5), size (0.04, 0.04) -> 64x56 px (area=0.0016 < 0.008)
        # 2) tiny noise box right near crop center -> wait, 2x2 px box should be dropped (<4px)
        # 3) huge box far off-center whose retained area inside crop is <40% -> dropped
        rec_hi = _build_record_from_image(
            img_path=hi_path,
            source="uavvaste_hf",
            record_id="uav_hi",
            boxes=[
                (2, 0.50, 0.50, 0.04, 0.04),        # kept small litter
                (2, 0.52, 0.52, 2.0 / 1600, 2.0 / 1400),  # 2x2 px -> dropped (<4px)
                (1, 0.125, 0.50, 0.25, 0.30),       # x in [0, 400] -> <40% retained inside crop
            ],
        )
        rec_hi.group_id = "grp_uav_hi"

        rec_lo = _build_record_from_image(
            img_path=lo_path,
            source="taco_kaggle",
            record_id="taco_lo",
            boxes=[(2, 0.50, 0.50, 0.04, 0.04)],
        )
        rec_syn = _make_v4_record(
            "syn_01", "syn_ctx", boxes=[(2, 0.5, 0.5, 0.02, 0.02)], width=1600, height=1400
        )

        out_img = tmp_path / "out" / "images" / "train"
        out_lbl = tmp_path / "out" / "labels" / "train"
        crops, stats = generate_native_train_crops(
            [rec_hi, rec_lo, rec_syn],
            out_img_dir=out_img,
            out_lbl_dir=out_lbl,
            crop_size=960,
            min_side=1200,
            small_area_frac=0.008,
            max_crops_per_img=2,
            min_area_retention=0.40,
            min_box_px=4.0,
            seed=42,
        )

        assert stats["crops_generated"] == 1
        assert stats["skipped_low_res"] == 1
        assert stats["skipped_source"] == 1
        assert stats["boxes_dropped_min_px"] == 1
        assert stats["boxes_dropped_retention"] == 1
        assert len(crops) == 1
        crop_rec = crops[0]
        assert crop_rec.source == "crop_native"
        assert crop_rec.group_id == "grp_uav_hi"
        assert crop_rec.width == 960 and crop_rec.height == 960
        assert Path(crop_rec.image_path).is_file()
        assert len(crop_rec.boxes) == 1
        assert crop_rec.boxes[0][0] == 2


class TestVerifyLeakageV4AndDryRun:
    def test_verify_no_leakage_v4_clean_and_violations(self) -> None:
        clean_splits = {
            "train": [
                _make_v4_record("tr1", "uavvaste_hf", clip_key="", group_id="g1", boxes=[(2, 0.5, 0.5, 0.1, 0.1)]),
                _make_v4_record("tr2", "crop_native", group_id="g1", image_path="/tmp/crop_native_tr1_0.jpg", boxes=[(2, 0.5, 0.5, 0.2, 0.2)]),
                _make_v4_record("tr3", "bdd100k_hf", clip_key="clip_a", group_id="g2", boxes=[(1, 0.5, 0.5, 0.2, 0.2)]),
            ],
            "val": [
                _make_v4_record("va1", "bdd100k_hf", clip_key="clip_b", group_id="g3", boxes=[(1, 0.5, 0.5, 0.2, 0.2)]),
            ],
            "test": [
                _make_v4_record("te1", "taco_kaggle", group_id="g4", boxes=[(2, 0.5, 0.5, 0.1, 0.1)]),
            ],
        }
        verify_no_leakage_v4(clean_splits)

        # Crop in val fails
        bad_crop = {
            **clean_splits,
            "val": [
                _make_v4_record("va_crop", "crop_native", group_id="g9", image_path="/tmp/crop_native_x.jpg", boxes=[(2, 0.5, 0.5, 0.2, 0.2)]),
            ],
        }
        with pytest.raises(AssertionError, match="Crop leakage"):
            verify_no_leakage_v4(bad_crop)

        # Synthetic in test fails
        bad_syn = {
            **clean_splits,
            "test": [
                _make_v4_record("te_syn", "syn_ctx", group_id="g10", image_path="/tmp/syn_ctx_0001.jpg", boxes=[(2, 0.5, 0.5, 0.2, 0.2)]),
            ],
        }
        with pytest.raises(AssertionError, match="Synthetic leakage"):
            verify_no_leakage_v4(bad_syn)

        # BDD100K clip split across train and val fails
        bad_clip = {
            **clean_splits,
            "val": [
                _make_v4_record("va_clip", "bdd100k_hf", clip_key="clip_a", group_id="g99", boxes=[(1, 0.5, 0.5, 0.2, 0.2)]),
            ],
        }
        with pytest.raises(AssertionError, match="Clip leakage"):
            verify_no_leakage_v4(bad_clip)

    def test_main_dry_run_creates_no_files(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        out_dir = tmp_path / "v4_out"
        yaml_out = tmp_path / "dataset_v4.yaml"
        report_out = tmp_path / "report.md"
        build_v4_main(
            [
                "--raw-root",
                str(tmp_path / "raw"),
                "--output-dir",
                str(out_dir),
                "--yaml-out",
                str(yaml_out),
                "--report-out",
                str(report_out),
                "--dry-run",
            ]
        )
        captured = capsys.readouterr().out
        parsed = json.loads(captured)
        assert parsed["dry_run"] is True
        assert not out_dir.exists()
        assert not yaml_out.exists()
        assert not report_out.exists()
