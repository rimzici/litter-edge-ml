from __future__ import annotations

from pathlib import Path
import sys

from PIL import Image, ImageDraw
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_dataset_v1 import (  # noqa: E402
    Record,
    cluster_near_duplicates,
    compute_dhash,
    compute_iou_xywh,
    format_yolo_label,
    greedy_nms,
    hamming_distance,
    merge_and_filter_autolabels,
    parse_yolo_label,
    remap_litter_boxes,
    stratified_group_split,
    verify_no_leakage,
)


class TestParseYoloLabel:
    def test_valid_multiline_and_blank_lines(self) -> None:
        text = "0 0.5 0.5 0.2 0.3\n\n  \n2 0.0 1.0 1.0 0.01\n1 0.25 0.75 0.1 0.2\n"
        boxes, invalid = parse_yolo_label(text)
        assert invalid == 0
        assert boxes == [
            (0, 0.5, 0.5, 0.2, 0.3),
            (2, 0.0, 1.0, 1.0, 0.01),
            (1, 0.25, 0.75, 0.1, 0.2),
        ]

    def test_empty_and_whitespace_only(self) -> None:
        for text in ("", "   \n\t\n  "):
            boxes, invalid = parse_yolo_label(text)
            assert boxes == []
            assert invalid == 0

    @pytest.mark.parametrize(
        "bad_line",
        [
            "0 0.5 0.5 0.2",  # wrong token count (4)
            "0 0.5 0.5 0.2 0.3 0.9",  # wrong token count (6)
            "2.0 0.5 0.5 0.2 0.3",  # float class id
            "-1 0.5 0.5 0.2 0.3",  # negative class id
            "1_0 0.5 0.5 0.2 0.3",  # underscore int literal
            "person 0.5 0.5 0.2 0.3",  # non-numeric class
            "0 abc 0.5 0.2 0.3",  # non-numeric float
            "0 -0.01 0.5 0.2 0.3",  # cx < 0
            "0 1.01 0.5 0.2 0.3",  # cx > 1
            "0 0.5 -0.1 0.2 0.3",  # cy < 0
            "0 0.5 1.1 0.2 0.3",  # cy > 1
            "0 0.5 0.5 0.0 0.3",  # w == 0
            "0 0.5 0.5 0.2 0.0",  # h == 0
            "0 0.5 0.5 1.2 0.3",  # w > 1
            "0 0.5 0.5 0.2 1.2",  # h > 1
            "0 nan 0.5 0.2 0.3",  # NaN
            "0 0.5 inf 0.2 0.3",  # inf
            "0 0.5 0.5 -inf 0.3",  # -inf
        ],
    )
    def test_invalid_lines_rejected(self, bad_line: str) -> None:
        text = f"{bad_line}\n2 0.5 0.5 0.1 0.1\n"
        boxes, invalid = parse_yolo_label(text)
        assert invalid == 1
        assert boxes == [(2, 0.5, 0.5, 0.1, 0.1)]


class TestRemapLitterBoxes:
    def test_remaps_all_classes_to_2(self) -> None:
        boxes = [(0, 0.1, 0.2, 0.3, 0.4), (1, 0.5, 0.5, 0.2, 0.2), (2, 0.8, 0.8, 0.1, 0.1)]
        remapped = remap_litter_boxes(boxes)
        assert remapped == [
            (2, 0.1, 0.2, 0.3, 0.4),
            (2, 0.5, 0.5, 0.2, 0.2),
            (2, 0.8, 0.8, 0.1, 0.1),
        ]

    def test_empty_list(self) -> None:
        assert remap_litter_boxes([]) == []


class TestComputeIouXywh:
    def test_identical_boxes(self) -> None:
        box = (0.5, 0.5, 0.4, 0.4)
        assert compute_iou_xywh(box, box) == pytest.approx(1.0)

    def test_disjoint_boxes(self) -> None:
        assert compute_iou_xywh((0.2, 0.2, 0.2, 0.2), (0.8, 0.8, 0.2, 0.2)) == pytest.approx(0.0)

    def test_touching_edges(self) -> None:
        # [0.1, 0.3] x [0.1, 0.3] and [0.3, 0.5] x [0.1, 0.3]
        assert compute_iou_xywh((0.2, 0.2, 0.2, 0.2), (0.4, 0.2, 0.2, 0.2)) == pytest.approx(0.0)

    def test_partial_known_overlap(self) -> None:
        # Box A: [0.2, 0.6] x [0.2, 0.6], area 0.16
        # Box B: [0.4, 0.8] x [0.2, 0.6], area 0.16
        # Intersection: [0.4, 0.6] x [0.2, 0.6] -> 0.2 * 0.4 = 0.08
        # Union: 0.16 + 0.16 - 0.08 = 0.24 -> IoU = 1/3
        iou = compute_iou_xywh((0.4, 0.4, 0.4, 0.4), (0.6, 0.4, 0.4, 0.4))
        assert iou == pytest.approx(1.0 / 3.0)

    @pytest.mark.parametrize(
        "box_a, box_b",
        [
            ((0.5, 0.5, 0.0, 0.2), (0.5, 0.5, 0.2, 0.2)),
            ((0.5, 0.5, 0.2, 0.0), (0.5, 0.5, 0.2, 0.2)),
            ((0.5, 0.5, 0.2, 0.2), (0.5, 0.5, -0.1, 0.2)),
        ],
    )
    def test_zero_or_negative_area(self, box_a, box_b) -> None:
        assert compute_iou_xywh(box_a, box_b) == 0.0


class TestGreedyNmsAndMergeAutolabels:
    def test_greedy_nms_per_class(self) -> None:
        dets = [
            (1, 0.5, 0.5, 0.4, 0.4, 0.70),
            (1, 0.51, 0.5, 0.4, 0.4, 0.90),
            (0, 0.5, 0.5, 0.4, 0.4, 0.85),  # different class, should survive
        ]
        kept = greedy_nms(dets, iou_thresh=0.65)
        assert len(kept) == 2
        assert (1, 0.51, 0.5, 0.4, 0.4, 0.90) in kept
        assert (0, 0.5, 0.5, 0.4, 0.4, 0.85) in kept

    def test_merge_and_filter_autolabels_full(self) -> None:
        litter = [
            (2, 0.2, 0.2, 0.2, 0.2),
            (2, 0.8, 0.8, 0.2, 0.2),
        ]
        coco_dets = [
            # Kept person at exact conf == 0.40, disjoint from litter
            (0, 0.1, 0.8, 0.1, 0.2, 0.40),
            # Dropped low conf (< 0.40)
            (0, 0.15, 0.8, 0.1, 0.2, 0.399),
            # Ignored COCO classes (bench=13, bottle=39)
            (13, 0.5, 0.5, 0.2, 0.2, 0.95),
            (39, 0.6, 0.6, 0.1, 0.1, 0.90),
            # Overlapping car(2) and truck(7) -> both map to vehicle(1), IoU >= 0.65 -> keep higher conf (car 0.88)
            (2, 0.5, 0.2, 0.3, 0.3, 0.88),
            (7, 0.51, 0.2, 0.3, 0.3, 0.72),
            # Vehicle classes bicycle(1), motorcycle(3), bus(5) kept when distinct
            (1, 0.3, 0.85, 0.08, 0.08, 0.60),
            (3, 0.42, 0.85, 0.08, 0.08, 0.61),
            (5, 0.55, 0.85, 0.10, 0.08, 0.62),
            # Car overlapping ground-truth litter at (0.2,0.2,0.2,0.2) with IoU >= 0.50 -> dropped
            (2, 0.2, 0.2, 0.18, 0.18, 0.92),  # IoU = 0.81 >= 0.50
            # Person overlapping ground-truth litter at (0.8,0.8,0.2,0.2) with IoU < 0.50 -> kept
            # [0.7,0.9]x[0.7,0.9] vs [0.78,0.98]x[0.7,0.9] -> inter=0.12*0.2=0.024, union=0.08-0.024=0.056 -> IoU~0.428 < 0.50
            (0, 0.88, 0.8, 0.2, 0.2, 0.75),
        ]

        combined, stats = merge_and_filter_autolabels(
            litter,
            coco_dets,
            conf_thresh=0.40,
            litter_iou_thresh=0.50,
            vehicle_nms_iou=0.65,
        )

        assert stats == {
            "kept_person": 2,
            "kept_vehicle": 4,
            "dropped_low_conf": 1,
            "dropped_other_class": 2,
            "dropped_nms": 1,
            "dropped_litter_overlap": 1,
        }
        assert len(combined) == len(litter) + 2 + 4
        assert combined[:2] == litter
        cls_counts = {c: sum(1 for b in combined if b[0] == c) for c in (0, 1, 2)}
        assert cls_counts == {0: 2, 1: 4, 2: 2}


class TestDhashAndHamming:
    @staticmethod
    def _make_gradient_image() -> Image.Image:
        img = Image.new("RGB", (64, 64), (0, 0, 0))
        draw = ImageDraw.Draw(img)
        for x in range(64):
            val = int((x / 63) * 255)
            draw.line([(x, 0), (x, 63)], fill=(val, val, val))
        draw.rectangle([8, 8, 28, 48], fill=(240, 20, 20))
        return img

    def test_identical_image_zero_distance(self) -> None:
        img = self._make_gradient_image()
        h1 = compute_dhash(img)
        h2 = compute_dhash(img.copy())
        assert hamming_distance(h1, h2) == 0

    def test_flipped_image_large_distance(self) -> None:
        img = self._make_gradient_image()
        flipped = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        dist = hamming_distance(compute_dhash(img), compute_dhash(flipped))
        assert dist > 5


class TestClusteringAndSplitting:
    @staticmethod
    def _make_rec(
        rec_id: str,
        source: str,
        sha: str,
        dhash: int,
        boxes: list[tuple[int, float, float, float, float]] | None = None,
    ) -> Record:
        boxes = boxes or []
        return Record(
            record_id=rec_id,
            source=source,
            image_path=f"/fake/{rec_id}.jpg",
            sha256=sha,
            dhash=dhash,
            boxes=boxes,
            has_litter=any(b[0] == 2 for b in boxes),
            has_pv=any(b[0] in (0, 1) for b in boxes),
        )

    def test_cluster_near_duplicates_within_source_and_cross_source(self) -> None:
        # 0b0 vs 0b111 (dist=3 <= 5) and 0b111 vs 0b111111 (dist=3 <= 5) transitively grouped
        r1 = self._make_rec("a1", "srcA", "sha1", 0b0)
        r2 = self._make_rec("a2", "srcA", "sha2", 0b111)
        r3 = self._make_rec("a3", "srcA", "sha3", 0b111111)
        # Same sha256 inside same source even with distant dhash groups together
        r4 = self._make_rec("a4", "srcA", "sha1", (1 << 63) - 1)
        # Unrelated image in srcA
        r5 = self._make_rec("a5", "srcA", "sha5", 0xFFFF0000FFFF0000)
        # Identical dhash in different source stays separate
        r6 = self._make_rec("b1", "srcB", "sha6", 0b0)

        mapping = cluster_near_duplicates([r5, r3, r1, r4, r2, r6], max_hamming=5)
        assert r1.group_id == r2.group_id == r3.group_id == r4.group_id == "srcA_ga1"
        assert r5.group_id == "srcA_ga5"
        assert r6.group_id == "srcB_gb1"
        assert mapping["a2"] == "srcA_ga1"
        assert mapping["b1"] == "srcB_gb1"

    def test_stratified_group_split_integrity_and_determinism(self) -> None:
        records: list[Record] = []
        # Create 10 near-duplicate pairs in stratum (srcA, litter=True, pv=False)
        for i in range(10):
            base_hash = i * 0x0101010101010101
            records.append(
                self._make_rec(
                    f"l_{i}_0", "srcA", f"sha_l_{i}_0", base_hash, [(2, 0.5, 0.5, 0.1, 0.1)]
                )
            )
            records.append(
                self._make_rec(
                    f"l_{i}_1", "srcA", f"sha_l_{i}_1", base_hash ^ 1, [(2, 0.5, 0.5, 0.1, 0.1)]
                )
            )

        # Create 3 groups in small stratum (srcB, litter=False, pv=True) -> all 3 splits non-empty
        for i in range(3):
            records.append(
                self._make_rec(
                    f"pv_{i}",
                    "srcB",
                    f"sha_pv_{i}",
                    (i + 1) * 0x1111111111111111,
                    [(0, 0.3, 0.5, 0.2, 0.4)],
                )
            )

        cluster_near_duplicates(records, max_hamming=5)
        splits1 = stratified_group_split(records, ratios=(0.8, 0.1, 0.1), seed=42)
        splits2 = stratified_group_split(records, ratios=(0.8, 0.1, 0.1), seed=42)

        assert all(len(splits1[s]) > 0 for s in ("train", "val", "test"))
        assert {r.record_id for r in splits1["train"]} == {
            r.record_id for r in splits2["train"]
        }
        assert {r.record_id for r in splits1["val"]} == {
            r.record_id for r in splits2["val"]
        }
        assert {r.record_id for r in splits1["test"]} == {
            r.record_id for r in splits2["test"]
        }

        # Verify small stratum srcB has >=1 record in train, val, test
        for s in ("train", "val", "test"):
            assert any(r.source == "srcB" for r in splits1[s])

        verify_no_leakage(splits1)


class TestVerifyNoLeakage:
    @staticmethod
    def _clean_splits() -> dict[str, list[Record]]:
        return {
            "train": [
                Record("r1", "s", "/1.jpg", "sha1", 1, [(2, 0.5, 0.5, 0.2, 0.2)], "g1")
            ],
            "val": [
                Record("r2", "s", "/2.jpg", "sha2", 2, [(0, 0.4, 0.4, 0.1, 0.2)], "g2")
            ],
            "test": [
                Record("r3", "s", "/3.jpg", "sha3", 3, [(1, 0.6, 0.6, 0.3, 0.2)], "g3")
            ],
        }

    def test_clean_passes(self) -> None:
        verify_no_leakage(self._clean_splits())

    def test_shared_sha256_raises(self) -> None:
        splits = self._clean_splits()
        splits["test"][0].sha256 = "sha1"
        with pytest.raises(AssertionError, match="SHA256"):
            verify_no_leakage(splits)

    def test_shared_group_id_raises(self) -> None:
        splits = self._clean_splits()
        splits["val"][0].group_id = "g1"
        with pytest.raises(AssertionError, match="Group"):
            verify_no_leakage(splits)

    def test_invalid_class_id_raises(self) -> None:
        splits = self._clean_splits()
        splits["train"][0].boxes = [(3, 0.5, 0.5, 0.2, 0.2)]
        with pytest.raises(AssertionError, match="class_id"):
            verify_no_leakage(splits)

    def test_oob_box_raises(self) -> None:
        splits = self._clean_splits()
        splits["val"][0].boxes = [(0, 1.05, 0.5, 0.2, 0.2)]
        with pytest.raises(AssertionError, match="Out-of-bounds"):
            verify_no_leakage(splits)


class TestFormatYoloLabel:
    def test_empty_returns_empty_string(self) -> None:
        assert format_yolo_label([]) == ""

    def test_formats_six_decimals(self) -> None:
        out = format_yolo_label([(0, 0.5, 0.25, 0.1234567, 0.2), (2, 0.1, 0.9, 0.05, 0.05)])
        assert out == "0 0.500000 0.250000 0.123457 0.200000\n2 0.100000 0.900000 0.050000 0.050000\n"
