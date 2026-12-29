"""Unit tests for scripts/eval_inference_tuning.py."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.eval_inference_tuning import (
    CLASS_NAMES,
    _select_tiled_records,
    class_aware_nms_xyxy,
    classify_box_size,
    compute_iou_xyxy,
    evaluate_per_source_metrics,
    evaluate_size_breakdown_for_class,
    extract_source_from_stem,
    generate_tiles,
    main,
    map_tile_boxes_to_global,
    match_detections_for_ap,
    sweep_confidence_thresholds,
)


def test_class_names_constant() -> None:
    assert CLASS_NAMES == {0: "person", 1: "vehicle", 2: "litter"}


class TestComputeIouXyxy:
    def test_identical_boxes(self) -> None:
        assert compute_iou_xyxy((10.0, 20.0, 50.0, 60.0), (10.0, 20.0, 50.0, 60.0)) == pytest.approx(
            1.0
        )

    def test_partial_overlap(self) -> None:
        # Box A: [0, 0, 10, 10] area=100; Box B: [5, 0, 15, 10] area=100; inter=50, union=150
        assert compute_iou_xyxy((0.0, 0.0, 10.0, 10.0), (5.0, 0.0, 15.0, 10.0)) == pytest.approx(
            1.0 / 3.0
        )

    def test_disjoint_and_touching_edges(self) -> None:
        assert compute_iou_xyxy((0.0, 0.0, 10.0, 10.0), (20.0, 20.0, 30.0, 30.0)) == 0.0
        assert compute_iou_xyxy((0.0, 0.0, 10.0, 10.0), (10.0, 0.0, 20.0, 10.0)) == 0.0

    def test_degenerate_boxes_return_zero(self) -> None:
        assert compute_iou_xyxy((10.0, 10.0, 10.0, 20.0), (0.0, 0.0, 20.0, 20.0)) == 0.0
        assert compute_iou_xyxy((20.0, 10.0, 10.0, 20.0), (0.0, 0.0, 30.0, 30.0)) == 0.0
        assert compute_iou_xyxy((0.0, 0.0, 10.0, 10.0), (0.0, 20.0, 10.0, 10.0)) == 0.0


class TestClassAwareNmsXyxy:
    def test_suppresses_same_class_keeps_different_class(self) -> None:
        dets = [
            (2, 0.0, 0.0, 100.0, 100.0, 0.90),
            (2, 5.0, 5.0, 100.0, 100.0, 0.80),  # high overlap with class 2 -> suppressed
            (0, 0.0, 0.0, 100.0, 100.0, 0.85),  # different class -> kept
        ]
        kept = class_aware_nms_xyxy(dets, iou_thresh=0.55)
        assert len(kept) == 2
        assert kept[0] == (2, 0.0, 0.0, 100.0, 100.0, 0.90)
        assert kept[1] == (0, 0.0, 0.0, 100.0, 100.0, 0.85)

    def test_keeps_disjoint_same_class_and_skips_degenerate(self) -> None:
        dets = [
            (1, 0.0, 0.0, 20.0, 20.0, 0.70),
            (1, 50.0, 50.0, 70.0, 70.0, 0.60),
            (1, 10.0, 10.0, 10.0, 20.0, 0.99),  # degenerate
        ]
        kept = class_aware_nms_xyxy(dets, iou_thresh=0.55)
        assert len(kept) == 2
        assert [d[5] for d in kept] == [0.70, 0.60]

    def test_empty_input(self) -> None:
        assert class_aware_nms_xyxy([]) == []


class TestGenerateTiles:
    def test_2x2_coverage_and_overlap(self) -> None:
        tiles = generate_tiles(1000, 800, grid=(2, 2), overlap=0.20)
        assert len(tiles) == 4
        # Every pixel in [0, 1000] x [0, 800] must fall inside at least one tile
        for px in (0, 250, 499, 500, 750, 999):
            for py in (0, 200, 399, 400, 600, 799):
                assert any(x1 <= px < x2 and y1 <= py < y2 for x1, y1, x2, y2 in tiles)
        # Adjacent horizontal tiles must overlap
        t0, t1 = tiles[0], tiles[1]
        assert t0[2] > t1[0]
        assert t1[2] == 1000
        assert tiles[2][3] == 800

    def test_single_grid_returns_full_frame(self) -> None:
        assert generate_tiles(640, 480, grid=(1, 1), overlap=0.20) == [(0, 0, 640, 480)]

    def test_non_positive_dimensions_edge(self) -> None:
        assert generate_tiles(0, 480) == []
        assert generate_tiles(640, -10) == []


class TestMapTileBoxesToGlobal:
    def test_shifts_and_clamps_to_image_bounds(self) -> None:
        tile = (400, 300, 900, 700)
        dets = [
            (2, 10.0, 20.0, 60.0, 70.0, 0.9),
            (2, 550.0, 350.0, 700.0, 500.0, 0.8),  # partially beyond 1000x800
        ]
        mapped = map_tile_boxes_to_global(dets, tile, img_w=1000, img_h=800)
        assert mapped[0] == (2, 410.0, 320.0, 460.0, 370.0, 0.9)
        assert mapped[1] == (2, 950.0, 650.0, 1000.0, 800.0, 0.8)

    def test_skips_out_of_bounds_or_degenerate(self) -> None:
        tile = (400, 300, 900, 700)
        dets = [
            (2, 700.0, 10.0, 800.0, 50.0, 0.9),  # gx1 >= 1000 -> clamped to [1000, 1000] -> skip
            (2, 50.0, 50.0, 40.0, 60.0, 0.8),  # degenerate
        ]
        assert map_tile_boxes_to_global(dets, tile, img_w=1000, img_h=800) == []
        assert map_tile_boxes_to_global([(2, 0.0, 0.0, 10.0, 10.0, 0.9)], tile, 0, 800) == []


class TestClassifyBoxSize:
    def test_thresholds_unscaled_and_scaled(self) -> None:
        assert classify_box_size(20.0, 20.0) == "small"  # 400 < 1024
        assert classify_box_size(32.0, 32.0) == "medium"  # 1024 == boundary -> medium
        assert classify_box_size(50.0, 50.0) == "medium"  # 2500 < 9216
        assert classify_box_size(96.0, 96.0) == "large"  # 9216 == boundary -> large
        # Scaled: 64x64 at ref_scale=0.5 -> 32x32 -> medium; 60x60 at 0.5 -> 30x30 -> small
        assert classify_box_size(60.0, 60.0, ref_scale=0.5) == "small"
        assert classify_box_size(-10.0, 50.0) == "small"


class TestMatchDetectionsForAp:
    def test_perfect_match_and_duplicate_fp(self) -> None:
        gt = {"img1": [(2, 10.0, 10.0, 50.0, 50.0)]}
        preds = {
            "img1": [
                (2, 10.0, 10.0, 50.0, 50.0, 0.95),
                (2, 12.0, 12.0, 50.0, 50.0, 0.80),  # duplicate on same GT -> FP
            ]
        }
        res = match_detections_for_ap(gt, preds, iou_thresh=0.50, conf_thresh=0.0)
        litter = res[2]
        assert litter["tp"] == 1
        assert litter["fp"] == 1
        assert litter["fn"] == 0
        assert litter["precision"] == pytest.approx(0.5)
        assert litter["recall"] == pytest.approx(1.0)
        assert litter["ap50"] == pytest.approx(1.0)

    def test_conf_filter_and_fp_before_tp_ap50(self) -> None:
        gt = {"img1": [(2, 0.0, 0.0, 20.0, 20.0)]}
        preds = {
            "img1": [
                (2, 100.0, 100.0, 120.0, 120.0, 0.90),  # FP rank 1
                (2, 0.0, 0.0, 20.0, 20.0, 0.60),  # TP rank 2
                (2, 0.0, 0.0, 20.0, 20.0, 0.10),  # below conf_thresh=0.25
            ]
        }
        res = match_detections_for_ap(gt, preds, iou_thresh=0.50, conf_thresh=0.25)
        litter = res[2]
        assert litter["tp"] == 1
        assert litter["fp"] == 1
        assert litter["fn"] == 0
        assert litter["ap50"] == pytest.approx(0.5)

    def test_empty_preds_and_unmatched_gt(self) -> None:
        gt = {"img1": [(0, 0.0, 0.0, 10.0, 10.0)], "img2": []}
        preds: dict[str, list[tuple[int, float, float, float, float, float]]] = {}
        res = match_detections_for_ap(gt, preds)
        assert res[0]["fn"] == 1
        assert res[0]["ap50"] == 0.0
        assert res[2]["tp"] == 0 and res[2]["fn"] == 0


class TestSweepConfidenceThresholds:
    def test_selects_tier1_and_tier2_operating_points(self) -> None:
        gt = {
            "img1": [
                (2, 0.0, 0.0, 20.0, 20.0),
                (2, 30.0, 30.0, 50.0, 50.0),
            ]
        }
        preds = {
            "img1": [
                (2, 0.0, 0.0, 20.0, 20.0, 0.80),  # TP
                (2, 30.0, 30.0, 50.0, 50.0, 0.30),  # TP only at conf <= 0.30
                (2, 100.0, 100.0, 120.0, 120.0, 0.25),  # FP at 0.25 (P=2/3=0.667, R=1.0)
                (2, 140.0, 140.0, 160.0, 160.0, 0.15),  # FP
                (2, 170.0, 170.0, 190.0, 190.0, 0.15),  # FP
            ]
        }
        sweep = sweep_confidence_thresholds(gt, preds)
        litter = sweep[2]
        assert len(litter["curve"]) == 15
        # At conf=0.30: TP=2, FP=0, FN=0 -> P=1.0, R=1.0, F1=1.0
        assert litter["best_f1"]["conf"] == 0.30
        assert litter["best_f1"]["f1"] == pytest.approx(1.0)
        assert litter["tier2_high_precision"]["precision"] >= 0.70
        # tier1 maximizes recall subject to precision >= 0.35 (lowest conf with R=1.0 & P>=0.35)
        assert litter["tier1_high_recall"]["recall"] == pytest.approx(1.0)
        assert litter["tier1_high_recall"]["precision"] >= 0.35

    def test_fallback_when_no_precision_meets_tier2(self) -> None:
        gt = {"img1": [(2, 0.0, 0.0, 20.0, 20.0)]}
        preds = {
            "img1": [
                (2, 100.0, 100.0, 120.0, 120.0, 0.90),  # FP
                (2, 200.0, 200.0, 220.0, 220.0, 0.90),  # FP
                (2, 0.0, 0.0, 20.0, 20.0, 0.50),  # TP -> max P is 1/3 = 0.333 < 0.35
            ]
        }
        sweep = sweep_confidence_thresholds(gt, preds, thresholds=[0.10, 0.50, 0.80])
        litter = sweep[2]
        assert litter["tier1_high_recall"] == litter["best_f1"]
        assert litter["tier2_high_precision"]["tp"] == 1
        assert litter["tier2_high_precision"]["conf"] == 0.50


class TestExtractSourceFromStem:
    @pytest.mark.parametrize(
        ("stem", "expected"),
        [
            ("uavvaste_zenodo_0001", "uavvaste_zenodo"),
            ("uavvaste_hf_0001", "uavvaste_hf"),
            ("plitterstreet_vid1_f002", "plitterstreet"),
            ("taco_kaggle_batch1_12", "taco_kaggle"),
            ("domestic_trash_img9", "domestic_trash"),
            ("waste_detection_yolo_44", "waste_detection_yolo"),
            ("garbage_detection_6cls_7", "garbage_detection_6cls"),
            ("garbage_dataset_plusyaml_2", "garbage_dataset_plusyaml"),
            ("uci_no_garbage_3", "uci_no_garbage"),
            ("visdrone_det_0000123", "visdrone_det"),
            ("exdark_hf_night_042", "exdark_hf"),
            ("coco_val2017_000000397133", "coco_val2017"),
            ("syn_ctx_00015", "syn_ctx"),
            ("syn_env_00088", "syn_env"),
            ("custom_unknown_cam_01", "other"),
        ],
    )
    def test_known_and_fallback(self, stem: str, expected: str) -> None:
        assert extract_source_from_stem(stem) == expected


class TestSelectTiledRecords:
    def test_filters_known_and_arbitrary_prefixes_and_falls_back(self) -> None:
        records = [
            ("uavvaste_hf_001", Path("a.jpg"), 640, 480),
            ("visdrone_det_002", Path("b.jpg"), 640, 480),
            ("custom_cam_003", Path("c.jpg"), 640, 480),
        ]
        # Default v2 tile_sources not present -> falls back cleanly to all records
        assert _select_tiled_records(
            records, {"plitterstreet", "uavvaste_zenodo", "taco_kaggle"}, None
        ) == records
        # Known v3 prefix match
        assert [
            r[0] for r in _select_tiled_records(records, {"uavvaste_hf"}, None)
        ] == ["uavvaste_hf_001"]
        # Arbitrary custom prefix not in KNOWN_SOURCE_PREFIXES
        assert [
            r[0] for r in _select_tiled_records(records, {"custom_cam"}, None)
        ] == ["custom_cam_003"]
        # 'all' or empty set returns all records
        assert _select_tiled_records(records, {"all"}, None) == records
        assert _select_tiled_records(records, set(), None) == records


class TestEvaluateSizeBreakdownForClass:
    def test_scaled_size_buckets_and_recall(self) -> None:
        # Image is 1280x960 -> ref_scale = 640 / 1280 = 0.5
        gt = {
            "img1": [
                (2, 0.0, 0.0, 40.0, 40.0),  # scaled 20x20=400 -> small (matched)
                (2, 100.0, 100.0, 200.0, 200.0),  # scaled 50x50=2500 -> medium (missed)
                (2, 300.0, 300.0, 600.0, 600.0),  # scaled 150x150=22500 -> large (matched)
                (0, 0.0, 0.0, 50.0, 50.0),  # different class -> ignored
            ]
        }
        preds = {
            "img1": [
                (2, 0.0, 0.0, 40.0, 40.0, 0.8),
                (2, 300.0, 300.0, 600.0, 600.0, 0.9),
                (2, 100.0, 100.0, 200.0, 200.0, 0.1),  # below conf_thresh=0.25
            ]
        }
        res = evaluate_size_breakdown_for_class(
            gt,
            preds,
            target_cls=2,
            ref_dim=640,
            img_sizes={"img1": (1280, 960)},
            conf_thresh=0.25,
        )
        assert res["small"] == {"gt_count": 1, "tp": 1, "fn": 0, "recall": pytest.approx(1.0)}
        assert res["medium"] == {"gt_count": 1, "tp": 0, "fn": 1, "recall": pytest.approx(0.0)}
        assert res["large"] == {"gt_count": 1, "tp": 1, "fn": 0, "recall": pytest.approx(1.0)}


class TestEvaluatePerSourceMetrics:
    def test_groups_by_source_prefix(self) -> None:
        gt = {
            "plitterstreet_01": [(2, 0.0, 0.0, 20.0, 20.0)],
            "uavvaste_zenodo_01": [(2, 0.0, 0.0, 20.0, 20.0)],
            "mystery_01": [(0, 10.0, 10.0, 30.0, 30.0)],
        }
        preds = {
            "plitterstreet_01": [(2, 0.0, 0.0, 20.0, 20.0, 0.9)],
            "uavvaste_zenodo_01": [],
            "mystery_01": [(0, 10.0, 10.0, 30.0, 30.0, 0.9)],
        }
        per_src = evaluate_per_source_metrics(gt, preds, iou_thresh=0.50, conf_thresh=0.25)
        assert set(per_src.keys()) == {"other", "plitterstreet", "uavvaste_zenodo"}
        assert per_src["plitterstreet"][2]["recall"] == pytest.approx(1.0)
        assert per_src["uavvaste_zenodo"][2]["fn"] == 1
        assert per_src["other"][0]["tp"] == 1


def test_cli_end_to_end_with_mocked_yolo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data_dir = tmp_path / "dataset"
    (data_dir / "images" / "test").mkdir(parents=True)
    (data_dir / "labels" / "test").mkdir(parents=True)

    img_path = data_dir / "images" / "test" / "plitterstreet_001.jpg"
    Image.new("RGB", (640, 480), color=(120, 120, 120)).save(img_path)
    (data_dir / "labels" / "test" / "plitterstreet_001.txt").write_text(
        "2 0.5 0.5 0.1 0.1\n", encoding="utf-8"
    )

    class _FakeTensor:
        def __init__(self, data: list) -> None:
            self._data = data

        def cpu(self) -> "_FakeTensor":
            return self

        def tolist(self) -> list:
            return self._data

    class _FakeBoxes:
        def __init__(self, xyxy: list, conf: list, cls: list) -> None:
            self.xyxy = _FakeTensor(xyxy)
            self.conf = _FakeTensor(conf)
            self.cls = _FakeTensor(cls)

        def __len__(self) -> int:
            return len(self.conf._data)

    class _FakeResult:
        def __init__(self, boxes: _FakeBoxes) -> None:
            self.boxes = boxes

    class _FakeYOLO:
        def __init__(self, weights: str) -> None:
            self.weights = weights

        def predict(self, image: Image.Image, imgsz: int = 640, augment: bool = False, **kwargs):
            if augment:
                raise RuntimeError("TTA unsupported for yolo26n")
            if image.size == (640, 480):
                # Exact match for GT box (cx=320, cy=240, w=64, h=48) -> [288, 216, 352, 264]
                return [_FakeResult(_FakeBoxes([[288.0, 216.0, 352.0, 264.0]], [0.88], [2.0]))]
            return [_FakeResult(_FakeBoxes([], [], []))]

    fake_ultralytics = types.ModuleType("ultralytics")
    fake_ultralytics.YOLO = _FakeYOLO
    monkeypatch.setitem(sys.modules, "ultralytics", fake_ultralytics)

    json_out = tmp_path / "out" / "bench.json"
    md_out = tmp_path / "out" / "bench.md"
    rc = main(
        [
            "--weights",
            "fake_best.pt",
            "--data-dir",
            str(data_dir),
            "--device",
            "cpu",
            "--modes",
            "single640,tta960,tiled2x2_640",
            "--json-out",
            str(json_out),
            "--md-out",
            str(md_out),
        ]
    )
    assert rc == 0
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    res = payload["results"]["fake_best.pt"]
    assert res["single640"]["status"] == "ok"
    assert res["single640"]["overall"]["litter"]["ap50"] == pytest.approx(1.0)
    assert res["tta960"]["status"] == "unsupported"
    assert res["tiled2x2_640"]["status"] == "ok"
    assert md_out.is_file()
    assert "Inference Tuning Benchmark Report" in md_out.read_text(encoding="utf-8")


def test_cli_tiled_handles_unmatched_default_tile_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "dataset_v3"
    (data_dir / "images" / "test").mkdir(parents=True)
    (data_dir / "labels" / "test").mkdir(parents=True)

    img_path = data_dir / "images" / "test" / "uavvaste_hf_001.jpg"
    Image.new("RGB", (640, 480), color=(120, 120, 120)).save(img_path)
    (data_dir / "labels" / "test" / "uavvaste_hf_001.txt").write_text(
        "2 0.5 0.5 0.1 0.1\n", encoding="utf-8"
    )

    class _FakeTensor:
        def __init__(self, data: list) -> None:
            self._data = data

        def cpu(self) -> "_FakeTensor":
            return self

        def tolist(self) -> list:
            return self._data

    class _FakeBoxes:
        def __init__(self, xyxy: list, conf: list, cls: list) -> None:
            self.xyxy = _FakeTensor(xyxy)
            self.conf = _FakeTensor(conf)
            self.cls = _FakeTensor(cls)

        def __len__(self) -> int:
            return len(self.conf._data)

    class _FakeResult:
        def __init__(self, boxes: _FakeBoxes) -> None:
            self.boxes = boxes

    class _FakeYOLO:
        def __init__(self, weights: str) -> None:
            self.weights = weights

        def predict(self, image: Image.Image, imgsz: int = 640, **kwargs):
            if image.size == (640, 480):
                return [_FakeResult(_FakeBoxes([[288.0, 216.0, 352.0, 264.0]], [0.85], [2.0]))]
            return [_FakeResult(_FakeBoxes([], [], []))]

    fake_ultralytics = types.ModuleType("ultralytics")
    fake_ultralytics.YOLO = _FakeYOLO
    monkeypatch.setitem(sys.modules, "ultralytics", fake_ultralytics)

    json_out = tmp_path / "out" / "bench.json"
    md_out = tmp_path / "out" / "bench.md"
    rc = main(
        [
            "--weights",
            "fake_best.pt",
            "--data-dir",
            str(data_dir),
            "--device",
            "cpu",
            "--modes",
            "tiled2x2_640",
            "--json-out",
            str(json_out),
            "--md-out",
            str(md_out),
        ]
    )
    assert rc == 0
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    res = payload["results"]["fake_best.pt"]["tiled2x2_640"]
    assert res["status"] == "ok"
    assert res["num_images"] == 1
    assert "uavvaste_hf" in res["per_source"]
    assert res["overall"]["litter"]["ap50"] == pytest.approx(1.0)
