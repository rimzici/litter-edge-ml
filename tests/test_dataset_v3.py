from __future__ import annotations

import json
from pathlib import Path
import sys

from PIL import Image
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_dataset_v2 import V2Record  # noqa: E402
from scripts.build_dataset_v3 import (  # noqa: E402
    COCO_EXCLUDED_LITTER_ADJACENT_IDS,
    COCO_PV_MAP,
    EXDARK_EXCLUDED_CLASSES,
    EXDARK_PV_MAP,
    HUMAN_GT_PV_SOURCES,
    SOURCE_PRIORITY_V3,
    VISDRONE_PV_MAP,
    global_dedup_and_cluster_v3,
    parse_coco_pv_filtered,
    parse_exdark_label,
    parse_visdrone_label,
    select_visdrone_diverse,
)


def _make_v3_record(
    record_id: str,
    source: str,
    sha256: str | None = None,
    dhash: int = 0,
    boxes: list[tuple[int, float, float, float, float]] | None = None,
    base_stem: str | None = None,
    image_path: str | None = None,
) -> V2Record:
    b = list(boxes) if boxes is not None else [(0, 0.5, 0.5, 0.2, 0.2)]
    return V2Record(
        record_id=record_id,
        source=source,
        image_path=image_path or f"/tmp/{source}/{record_id}.jpg",
        sha256=sha256 or f"sha_{record_id}",
        dhash=dhash,
        boxes=b,
        base_stem=record_id if base_stem is None else base_stem,
        width=1280,
        height=720,
        has_litter=any(x[0] == 2 for x in b),
        has_pv=any(x[0] in (0, 1) for x in b),
    )


class TestConstantsV3:
    def test_constants_match_spec(self) -> None:
        assert SOURCE_PRIORITY_V3[0] == "uavvaste_hf"
        assert SOURCE_PRIORITY_V3[-1] == "uci_no_garbage"
        assert HUMAN_GT_PV_SOURCES == {"visdrone_det", "exdark_hf", "coco_val2017"}
        assert EXDARK_EXCLUDED_CLASSES == {"bottle", "cup"}
        assert 44 in COCO_EXCLUDED_LITTER_ADJACENT_IDS
        assert 27 in COCO_EXCLUDED_LITTER_ADJACENT_IDS
        assert COCO_PV_MAP == {1: 0, 2: 1, 3: 1, 4: 1, 6: 1, 8: 1}
        assert VISDRONE_PV_MAP[1] == 0 and VISDRONE_PV_MAP[2] == 0
        assert VISDRONE_PV_MAP[4] == 1 and VISDRONE_PV_MAP[10] == 1
        assert EXDARK_PV_MAP["people"] == 0 and EXDARK_PV_MAP["motorbike"] == 1


class TestParseVisdroneLabel:
    def test_valid_ignored_oob_and_malformed(self) -> None:
        text = (
            "\n"
            "100,50,200,100,1,1,0,0\n"       # pedestrian -> 0
            "300,200,100,100,1,2,0,0\n"     # people -> 0
            "0,0,100,50,1,4,0,0\n"          # car -> 1
            "950,450,100,100,1,10,0,0\n"    # motor OOB clamped to [950..1000, 450..500]
            "10,10,50,50,0,4,0,0\n"         # score=0 ignored
            "10,10,50,50,1,0,0,0\n"         # cat 0 ignored-regions
            "10,10,50,50,1,11,0,0\n"        # cat 11 others
            "10,10,0,50,1,4,0,0\n"          # bw=0 degenerate
            "1100,10,50,50,1,4,0,0\n"       # completely outside image -> clamped w=0
            "bad,line,only,four\n"          # malformed
            "10,10,nan,50,1,4,0,0\n"        # non-finite
        )
        boxes, skipped = parse_visdrone_label(text, img_w=1000, img_h=500)
        assert skipped == 7
        assert len(boxes) == 4
        assert boxes[0] == pytest.approx((0, 0.2, 0.2, 0.2, 0.2))
        assert boxes[1] == pytest.approx((0, 0.35, 0.5, 0.1, 0.2))
        assert boxes[2] == pytest.approx((1, 0.05, 0.05, 0.1, 0.1))
        assert boxes[3] == pytest.approx((1, 0.975, 0.95, 0.05, 0.1))

    def test_invalid_image_dims_skips_all(self) -> None:
        text = "10,10,20,20,1,1,0,0\n"
        boxes, skipped = parse_visdrone_label(text, img_w=0, img_h=500)
        assert boxes == []
        assert skipped == 1


class TestParseExdarkLabel:
    def test_valid_mapping_comments_clamping_and_skips(self) -> None:
        text = (
            "% bbGt version=3\n"
            "\n"
            "People 100 50 200 100 0 0 0 0 0 0 0\n"
            "Car -20 400 120 150 0 0 0 0 0 0 0\n"  # clamped to [0..100, 400..500]
            "Motorbike 200 100 100 50 0\n"
            "Bus 300 200 200 100 0\n"
            "Bicycle 400 50 50 50 0\n"
            "Chair 10 10 40 40 0\n"                # non-PV skipped
            "Car 10 10 0 40 0\n"                   # bw=0 skipped
            "Car bad 10 40 40\n"                   # malformed skipped
            "Car 10 10 20\n"                       # too few tokens
        )
        boxes, exclude_img, skipped = parse_exdark_label(text, img_w=1000, img_h=500)
        assert exclude_img is False
        assert skipped == 4
        assert len(boxes) == 5
        assert boxes[0] == pytest.approx((0, 0.2, 0.2, 0.2, 0.2))
        assert boxes[1] == pytest.approx((1, 0.05, 0.9, 0.1, 0.2))
        assert boxes[2] == pytest.approx((1, 0.25, 0.25, 0.1, 0.1))
        assert boxes[3] == pytest.approx((1, 0.4, 0.5, 0.2, 0.2))
        assert boxes[4] == pytest.approx((1, 0.425, 0.15, 0.05, 0.1))

    @pytest.mark.parametrize("excluded_tok", ["Bottle", "bottle", "Cup", "cup"])
    def test_bottle_or_cup_excludes_entire_image(self, excluded_tok: str) -> None:
        text = (
            "% bbGt version=3\n"
            "People 100 50 200 100 0\n"
            f"{excluded_tok} 200 200 30 60 0\n"
            "Car 300 100 100 80 0\n"
        )
        boxes, exclude_img, skipped = parse_exdark_label(text, img_w=1000, img_h=500)
        assert boxes == []
        assert exclude_img is True
        assert skipped == 0


class TestParseCocoPvFiltered:
    def test_excludes_litter_adjacent_and_keeps_clean_pv(self, tmp_path: Path) -> None:
        coco = {
            "images": [
                {"id": 1, "file_name": "clean_pv.jpg", "width": 1000, "height": 500},
                {"id": 2, "file_name": "has_bottle.jpg", "width": 1000, "height": 500},
                {"id": 3, "file_name": "has_backpack.jpg", "width": 1000, "height": 500},
                {"id": 4, "file_name": "has_cup.jpg", "width": 1000, "height": 500},
                {"id": 5, "file_name": "no_pv_only_dog.jpg", "width": 1000, "height": 500},
                {"id": 6, "file_name": "empty.jpg", "width": 1000, "height": 500},
            ],
            "annotations": [
                # Image 1: valid person + car w/ tiny 1e-3 overshoot + ignored dog + degenerate box
                {"id": 1, "image_id": 1, "category_id": 1, "bbox": [100, 50, 200, 100]},
                {"id": 2, "image_id": 1, "category_id": 3, "bbox": [-0.5, 0, 100.5, 500.4]},
                {"id": 3, "image_id": 1, "category_id": 18, "bbox": [400, 100, 50, 50]},  # dog
                {"id": 4, "image_id": 1, "category_id": 2, "bbox": [10, 10, 0, 50]},       # bw=0
                {"id": 5, "image_id": 1, "category_id": 8, "bbox": [-10, 10, 50, 50]},     # >1e-3 OOB
                # Image 2: person + bottle (44) -> whole image excluded
                {"id": 6, "image_id": 2, "category_id": 1, "bbox": [50, 50, 100, 200]},
                {"id": 7, "image_id": 2, "category_id": 44, "bbox": [10, 10, 20, 40]},
                # Image 3: car + backpack (27) -> whole image excluded
                {"id": 8, "image_id": 3, "category_id": 3, "bbox": [50, 50, 200, 100]},
                {"id": 9, "image_id": 3, "category_id": 27, "bbox": [20, 20, 30, 30]},
                # Image 4: bus + cup (47) -> whole image excluded
                {"id": 10, "image_id": 4, "category_id": 6, "bbox": [50, 50, 200, 100]},
                {"id": 11, "image_id": 4, "category_id": 47, "bbox": [20, 20, 30, 30]},
                # Image 5: only dog -> dropped (0 PV boxes)
                {"id": 12, "image_id": 5, "category_id": 18, "bbox": [100, 100, 80, 80]},
            ],
        }
        coco_path = tmp_path / "instances_val2017.json"
        coco_path.write_text(json.dumps(coco), encoding="utf-8")

        boxes_by_name, stats = parse_coco_pv_filtered(coco_path)
        assert list(boxes_by_name.keys()) == ["clean_pv.jpg"]
        assert len(boxes_by_name["clean_pv.jpg"]) == 2
        assert boxes_by_name["clean_pv.jpg"][0] == pytest.approx((0, 0.2, 0.2, 0.2, 0.2))
        assert boxes_by_name["clean_pv.jpg"][1] == pytest.approx((1, 0.05, 0.5, 0.1, 1.0))
        assert stats["images_excluded_litter_adjacent"] == 3
        assert stats["images_kept"] == 1
        assert stats["images_dropped_no_pv"] == 2
        assert stats["kept_person_boxes"] == 1
        assert stats["kept_vehicle_boxes"] == 1
        assert stats["invalid_boxes"] == 2


class TestSelectVisdroneDiverse:
    def test_prioritizes_multi_object_both_pv_and_is_deterministic(self) -> None:
        dense_both = [
            _make_v3_record(
                f"dense_{i}",
                "visdrone_det",
                boxes=[
                    (0, 0.2, 0.2, 0.1, 0.2),
                    (1, 0.5, 0.5, 0.2, 0.2),
                    (1, 0.7, 0.6, 0.2, 0.2),
                ],
            )
            for i in range(4)
        ]
        mid_tier = [
            _make_v3_record(
                f"mid_{i}",
                "visdrone_det",
                boxes=[(1, 0.2 * (j + 1), 0.5, 0.1, 0.1) for j in range(3)],
            )
            for i in range(3)
        ]
        sparse_single = [
            _make_v3_record(
                f"sparse_{i}",
                "visdrone_det",
                boxes=[(1, 0.5, 0.5, 0.2, 0.2)],
            )
            for i in range(5)
        ]
        all_recs = sparse_single + mid_tier + dense_both

        sel_a = select_visdrone_diverse(all_recs, cap=6, seed=42)
        sel_b = select_visdrone_diverse(list(reversed(all_recs)), cap=6, seed=42)

        assert len(sel_a) == 6
        assert [r.record_id for r in sel_a] == [r.record_id for r in sel_b]
        # All 4 dense_both records must be selected first
        assert {f"dense_{i}" for i in range(4)}.issubset({r.record_id for r in sel_a})
        assert select_visdrone_diverse(all_recs, cap=0, seed=42) == []
        assert len(select_visdrone_diverse(all_recs, cap=50, seed=42)) == len(all_recs)

    def test_balances_brightness_bins_when_images_exist(self, tmp_path: Path) -> None:
        recs: list[V2Record] = []
        for idx, luma in enumerate([20, 25, 30, 220, 225, 230]):
            img_p = tmp_path / f"img_{idx}.jpg"
            Image.new("RGB", (32, 32), (luma, luma, luma)).save(img_p)
            recs.append(
                _make_v3_record(
                    f"vd_{idx}",
                    "visdrone_det",
                    boxes=[
                        (0, 0.2, 0.2, 0.1, 0.1),
                        (1, 0.5, 0.5, 0.1, 0.1),
                        (1, 0.7, 0.7, 0.1, 0.1),
                    ],
                    image_path=str(img_p),
                )
            )

        selected = select_visdrone_diverse(recs, cap=4, seed=42)
        selected_ids = {r.record_id for r in selected}
        # Round-robin across dark (0,1,2) and bright (3,4,5) bins picks 2 from each
        dark_count = sum(1 for r_id in selected_ids if r_id in {"vd_0", "vd_1", "vd_2"})
        bright_count = sum(1 for r_id in selected_ids if r_id in {"vd_3", "vd_4", "vd_5"})
        assert dark_count == 2
        assert bright_count == 2


class TestGlobalDedupAndClusterV3:
    def test_priority_puts_uavvaste_hf_above_waste_detection_yolo(self) -> None:
        # Cross-source exact sha256 dup + cross-source near dhash dup (hamming=2)
        wy_exact = _make_v3_record(
            "wy_1",
            "waste_detection_yolo",
            sha256="dup_sha",
            dhash=0x0000FFFFFFFF0000,
        )
        uav_exact = _make_v3_record(
            "uav_1",
            "uavvaste_hf",
            sha256="dup_sha",
            dhash=0x0000FFFFFFFF0000,
        )
        wy_near = _make_v3_record(
            "wy_2",
            "waste_detection_yolo",
            sha256="sha_wy2",
            dhash=0b11110000 ^ 0b00000011,  # hamming=2 from uav_2
        )
        uav_near = _make_v3_record(
            "uav_2",
            "uavvaste_hf",
            sha256="sha_uav2",
            dhash=0b11110000,
        )
        # Same-source near-dup should survive and share group_id
        uav_same_near = _make_v3_record(
            "uav_3",
            "uavvaste_hf",
            sha256="sha_uav3",
            dhash=0b11110000 ^ 0b00000001,  # hamming=1 from uav_2
        )
        visdrone_distinct = _make_v3_record(
            "vd_1",
            "visdrone_det",
            sha256="sha_vd1",
            dhash=0xFFFFFFFFFFFFFFFF,
        )

        surviving, stats = global_dedup_and_cluster_v3(
            [wy_exact, uav_exact, wy_near, uav_near, uav_same_near, visdrone_distinct],
            max_hamming=5,
        )

        surv_ids = {r.record_id for r in surviving}
        assert surv_ids == {"uav_1", "uav_2", "uav_3", "vd_1"}
        assert stats["dropped_exact_sha256"] == 1
        assert stats["dropped_cross_source_dhash"] == 1
        assert stats["near_dup_groups_merged"] == 1
        by_id = {r.record_id: r for r in surviving}
        assert by_id["uav_2"].group_id == by_id["uav_3"].group_id
        assert by_id["uav_1"].group_id != by_id["uav_2"].group_id
