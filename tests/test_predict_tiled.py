"""Unit tests for scripts/predict_tiled.py."""

from __future__ import annotations

import json
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.eval_inference_tuning import generate_tiles
from scripts.predict_tiled import (
    compute_ios_xyxy,
    draw_detections,
    main,
    merge_tile_detections,
    parse_grid,
    run_tiled_predict,
)


class _TensorLike:
    """Minimal tensor-like wrapper exposing .cpu().tolist() for mock YOLO boxes."""

    def __init__(self, data: list[Any]) -> None:
        self._data = data

    def cpu(self) -> _TensorLike:
        return self

    def tolist(self) -> list[Any]:
        return self._data


class _MockYOLO:
    """Lightweight mock YOLO model returning per-crop predictions keyed by crop size."""

    def __init__(
        self,
        preds_by_call: list[list[tuple[int, float, float, float, float, float]]] | None = None,
        use_tensor_like: bool = True,
    ) -> None:
        self.preds_by_call = preds_by_call or []
        self.use_tensor_like = use_tensor_like
        self.calls: list[dict[str, Any]] = []
        self._crop_idx = 0

    def predict(
        self,
        crops: list[Image.Image],
        imgsz: int = 640,
        conf: float = 0.25,
        iou: float = 0.70,
        device: str = "mps",
        verbose: bool = False,
    ) -> list[Any]:
        self.calls.append(
            {
                "num_crops": len(crops),
                "crop_sizes": [c.size for c in crops],
                "imgsz": imgsz,
                "conf": conf,
                "iou": iou,
                "device": device,
                "verbose": verbose,
            }
        )
        results: list[Any] = []
        for _ in crops:
            items = (
                self.preds_by_call[self._crop_idx]
                if self._crop_idx < len(self.preds_by_call)
                else []
            )
            self._crop_idx += 1

            if not items:
                results.append(SimpleNamespace(boxes=None))
                continue

            xyxy = [[x1, y1, x2, y2] for _c, x1, y1, x2, y2, _cf in items]
            cls_ids = [c for c, *_ in items]
            confs = [cf for *_, cf in items]

            if self.use_tensor_like:
                boxes = SimpleNamespace(
                    xyxy=_TensorLike(xyxy),
                    cls=_TensorLike(cls_ids),
                    conf=_TensorLike(confs),
                )
            else:
                boxes = SimpleNamespace(
                    xyxy=np.asarray(xyxy, dtype=float),
                    cls=cls_ids,
                    conf=confs,
                )
            results.append(SimpleNamespace(boxes=boxes))
        return results


# ---------------------------------------------------------------------------
# parse_grid tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("2x2", (2, 2)),
        ("3X4", (3, 4)),
        (" 1x3 ", (1, 3)),
        ("3x3", (3, 3)),
    ],
)
def test_parse_grid_valid(raw: str, expected: tuple[int, int]) -> None:
    assert parse_grid(raw) == expected


@pytest.mark.parametrize("raw", ["0x2", "abc", "-1x2", "2x2x2", "", "2x0", "2.5x2"])
def test_parse_grid_invalid(raw: str) -> None:
    with pytest.raises(ValueError):
        parse_grid(raw)


# ---------------------------------------------------------------------------
# compute_ios_xyxy tests
# ---------------------------------------------------------------------------


def test_compute_ios_xyxy_identical() -> None:
    box = (10.0, 20.0, 50.0, 80.0)
    assert compute_ios_xyxy(box, box) == pytest.approx(1.0)


def test_compute_ios_xyxy_contained_sliver() -> None:
    large = (0.0, 0.0, 100.0, 100.0)
    sliver = (10.0, 10.0, 20.0, 50.0)
    assert compute_ios_xyxy(large, sliver) == pytest.approx(1.0)
    assert compute_ios_xyxy(sliver, large) == pytest.approx(1.0)


def test_compute_ios_xyxy_partial_overlap() -> None:
    # Box A: 10x10 = 100; Box B: 20x10 = 200; intersection: 5x10 = 50 -> 50 / 100 = 0.5
    box_a = (0.0, 0.0, 10.0, 10.0)
    box_b = (5.0, 0.0, 25.0, 10.0)
    assert compute_ios_xyxy(box_a, box_b) == pytest.approx(0.5)


def test_compute_ios_xyxy_disjoint_and_degenerate() -> None:
    assert compute_ios_xyxy((0.0, 0.0, 10.0, 10.0), (10.0, 0.0, 20.0, 10.0)) == 0.0
    assert compute_ios_xyxy((0.0, 0.0, 10.0, 10.0), (20.0, 20.0, 30.0, 30.0)) == 0.0
    assert compute_ios_xyxy((10.0, 0.0, 10.0, 10.0), (0.0, 0.0, 20.0, 20.0)) == 0.0
    assert compute_ios_xyxy((20.0, 10.0, 10.0, 20.0), (0.0, 0.0, 30.0, 30.0)) == 0.0


# ---------------------------------------------------------------------------
# merge_tile_detections tests
# ---------------------------------------------------------------------------


def test_merge_tile_detections_empty() -> None:
    assert merge_tile_detections([]) == []


def test_merge_tile_detections_drops_degenerate_and_sorts_desc() -> None:
    dets = [
        (0, 10.0, 10.0, 10.0, 30.0, 0.99),  # zero width
        (1, 10.0, 40.0, 50.0, 20.0, 0.95),  # inverted y
        (2, 100.0, 100.0, 130.0, 130.0, 0.45),
        (0, 10.0, 10.0, 50.0, 80.0, 0.85),
    ]
    merged = merge_tile_detections(dets)
    assert merged == [
        (0, 10.0, 10.0, 50.0, 80.0, 0.85),
        (2, 100.0, 100.0, 130.0, 130.0, 0.45),
    ]


def test_merge_tile_detections_high_iou_suppression() -> None:
    high = (2, 100.0, 100.0, 140.0, 140.0, 0.90)
    dup = (2, 102.0, 101.0, 141.0, 139.0, 0.72)
    merged = merge_tile_detections([dup, high], iou_thresh=0.45, ios_thresh=0.75)
    assert merged == [high]


def test_merge_tile_detections_edge_sliver_ios_suppression() -> None:
    # Full object (100x100) vs truncated border sliver (15x100) with low IoU (0.15) but IoS=1.0
    full_box = (0, 100.0, 100.0, 200.0, 200.0, 0.88)
    sliver = (0, 185.0, 100.0, 200.0, 200.0, 0.62)
    merged = merge_tile_detections([sliver, full_box], iou_thresh=0.45, ios_thresh=0.75)
    assert merged == [full_box]


def test_merge_tile_detections_keeps_adjacent_same_class_and_overlapping_diff_class() -> None:
    litter_a = (2, 10.0, 10.0, 30.0, 30.0, 0.70)
    litter_b = (2, 32.0, 10.0, 52.0, 30.0, 0.65)  # adjacent distinct object
    person_overlap = (0, 10.0, 10.0, 32.0, 35.0, 0.90)  # overlaps litter_a, different class
    merged = merge_tile_detections([litter_b, litter_a, person_overlap])
    assert merged == [person_overlap, litter_a, litter_b]


# ---------------------------------------------------------------------------
# run_tiled_predict tests
# ---------------------------------------------------------------------------


def test_run_tiled_predict_global_plus_tiles_chunking_and_mapping() -> None:
    img = Image.new("RGB", (1000, 800), color=(120, 120, 120))
    grid = (3, 3)
    overlap = 0.20
    expected_tiles = generate_tiles(1000, 800, grid=grid, overlap=overlap)
    assert len(expected_tiles) == 9

    # Tile index 4 is center tile; tile index 8 is bottom-right tile; index 9 is global frame.
    center_tx1, center_ty1, _cx2, _cy2 = expected_tiles[4]
    preds_by_call: list[list[tuple[int, float, float, float, float, float]]] = [[] for _ in range(10)]
    # Small litter inside center tile + duplicate in global frame (with lower conf)
    preds_by_call[4] = [(2, 10.0, 20.0, 35.0, 45.0, 0.82)]
    # Bottom-right tile has a box extending past tile/image edge to test clamping
    br_tx1, br_ty1, br_tx2, br_ty2 = expected_tiles[8]
    br_w = br_tx2 - br_tx1
    br_h = br_ty2 - br_ty1
    preds_by_call[8] = [(0, br_w - 40.0, br_h - 30.0, br_w + 25.0, br_h + 15.0, 0.91)]
    # Global pass detects duplicate of center litter (lower conf -> suppressed) + large vehicle
    preds_by_call[9] = [
        (2, center_tx1 + 10.0, center_ty1 + 20.0, center_tx1 + 35.0, center_ty1 + 45.0, 0.55),
        (1, 50.0, 100.0, 450.0, 400.0, 0.88),
    ]

    model = _MockYOLO(preds_by_call=preds_by_call, use_tensor_like=True)
    dets = run_tiled_predict(
        model=model,
        image=img,
        grid=grid,
        overlap=overlap,
        imgsz=640,
        conf=0.25,
        iou=0.45,
        ios_thresh=0.75,
        include_global=True,
        device="cpu",
    )

    # 10 total crops (9 tiles + 1 global) batched in chunks of 8 -> 2 predict() calls: 8 + 2
    assert [c["num_crops"] for c in model.calls] == [8, 2]
    assert model.calls[1]["crop_sizes"][-1] == (1000, 800)

    assert len(dets) == 3
    # Sorted descending by confidence: person (0.91), vehicle (0.88), litter (0.82)
    assert dets[0][0] == 0
    assert dets[0][1:] == pytest.approx((br_tx1 + br_w - 40.0, br_ty1 + br_h - 30.0, 1000.0, 800.0, 0.91))
    assert dets[1] == pytest.approx((1, 50.0, 100.0, 450.0, 400.0, 0.88))
    assert dets[2] == pytest.approx(
        (2, center_tx1 + 10.0, center_ty1 + 20.0, center_tx1 + 35.0, center_ty1 + 45.0, 0.82)
    )


def test_run_tiled_predict_dedup_across_overlapping_tiles_and_no_global() -> None:
    img = Image.new("RGB", (1000, 800))
    tiles = generate_tiles(1000, 800, grid=(2, 1), overlap=0.20)
    assert len(tiles) == 2

    # Place the exact same physical object in the overlap region of tile 0 and tile 1
    obj_gx1, obj_gy1, obj_gx2, obj_gy2 = 480.0, 200.0, 520.0, 260.0
    t0x1, t0y1, _, _ = tiles[0]
    t1x1, t1y1, _, _ = tiles[1]
    preds_by_call = [
        [(2, obj_gx1 - t0x1, obj_gy1 - t0y1, obj_gx2 - t0x1, obj_gy2 - t0y1, 0.60)],
        [(2, obj_gx1 - t1x1, obj_gy1 - t1y1, obj_gx2 - t1x1, obj_gy2 - t1y1, 0.85)],
    ]

    model = _MockYOLO(preds_by_call=preds_by_call, use_tensor_like=False)
    dets = run_tiled_predict(
        model=model,
        image=img,
        grid=(2, 1),
        overlap=0.20,
        include_global=False,
    )

    assert len(model.calls) == 1
    assert model.calls[0]["num_crops"] == 2
    assert dets == [pytest.approx((2, obj_gx1, obj_gy1, obj_gx2, obj_gy2, 0.85))]


def test_run_tiled_predict_grid_1x1_single_pass_no_duplicate_global() -> None:
    img = Image.new("RGB", (640, 480))
    model = _MockYOLO(
        preds_by_call=[[(1, 10.0, 20.0, 110.0, 120.0, 0.77)]],
        use_tensor_like=False,
    )
    dets = run_tiled_predict(
        model=model,
        image=img,
        grid=(1, 1),
        include_global=True,
    )

    assert len(model.calls) == 1
    assert model.calls[0]["num_crops"] == 1
    assert model.calls[0]["crop_sizes"] == [(640, 480)]
    assert dets == [(1, 10.0, 20.0, 110.0, 120.0, 0.77)]


# ---------------------------------------------------------------------------
# draw_detections tests
# ---------------------------------------------------------------------------


def test_draw_detections_empty_returns_rgb_copy_without_mutation() -> None:
    img = Image.new("L", (320, 240), color=100)
    before = img.tobytes()

    out = draw_detections(img, [])
    assert out.mode == "RGB"
    assert out.size == (320, 240)
    assert out is not img
    assert img.tobytes() == before


def test_draw_detections_multiclass_top_edge_and_unknown_class() -> None:
    img = Image.new("RGB", (900, 600), color=(40, 40, 40))
    before = img.tobytes()

    dets = [
        (0, 10.0, 2.0, 120.0, 200.0, 0.92),    # near top edge (label falls inside/below top-left)
        (1, 200.0, 150.0, 450.0, 350.0, 0.88),
        (2, 500.0, 300.0, 540.0, 340.0, 0.76),
        (99, 700.0, 100.0, 895.0, 250.0, 0.51),  # unknown class ID fallback color & label
    ]
    out = draw_detections(img, dets)

    assert out.mode == "RGB"
    assert out.size == (900, 600)
    assert img.tobytes() == before
    assert out.tobytes() != before


def test_direct_script_invocation_help() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    script_path = repo_root / "scripts" / "predict_tiled.py"
    proc = subprocess.run(
        [sys.executable, str(script_path), "--help"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--model" in proc.stdout
    assert "--no-global" in proc.stdout


def test_cli_main_writes_annotated_image_and_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source_path = tmp_path / "sample.jpg"
    Image.new("RGB", (640, 480), color=(80, 90, 100)).save(source_path)

    out_img = tmp_path / "nested" / "annotated.png"
    out_json = tmp_path / "nested" / "report.json"

    fake_model = _MockYOLO(
        preds_by_call=[
            [(2, 20.0, 30.0, 60.0, 70.0, 0.84)],
            [(0, 100.0, 50.0, 220.0, 350.0, 0.93)],
        ],
        use_tensor_like=True,
    )
    fake_ultralytics = types.ModuleType("ultralytics")
    fake_ultralytics.YOLO = lambda _weights: fake_model  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ultralytics", fake_ultralytics)

    rc = main(
        [
            "--model",
            "dummy.pt",
            "--source",
            str(source_path),
            "--output",
            str(out_img),
            "--json-out",
            str(out_json),
            "--grid",
            "2x1",
            "--no-global",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    assert out_img.is_file()
    assert out_json.is_file()

    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["image_size"] == {"width": 640, "height": 480}
    assert report["tile_count"] == 2
    assert report["config"]["include_global"] is False
    assert report["counts_by_class"] == {"person": 1, "vehicle": 0, "litter": 1}
    assert len(report["detections"]) == 2
    assert report["detections"][0]["class_name"] == "person"
    assert report["detections"][1]["class_name"] == "litter"

    stdout = capsys.readouterr().out
    assert "640x480" in stdout
    assert "passes=2" in stdout
    assert "detections=2" in stdout
