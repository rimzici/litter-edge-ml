from __future__ import annotations

import json
from pathlib import Path
import random
import sys

from PIL import Image
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_dataset_v1 import hamming_distance  # noqa: E402
from scripts.build_dataset_v2 import (  # noqa: E402
    SOURCE_PRIORITY,
    V2Record,
    canonical_base_stem,
    deduplicate_rf_within_source,
    extract_plitter_clip_key,
    global_dedup_and_cluster,
    parse_coco_annotations,
    parse_yolo_or_polygon_label,
    resize_max_side,
    sample_by_small_object_priority,
    sample_plitter_across_clips,
    stratified_group_split_v2,
    verify_no_leakage_v2,
)


def _make_record(
    record_id: str,
    source: str = "domestic_trash",
    sha256: str | None = None,
    dhash: int = 0,
    boxes: list[tuple[int, float, float, float, float]] | None = None,
    base_stem: str | None = None,
    clip_key: str = "",
    width: int = 640,
    height: int = 480,
    group_id: str = "",
) -> V2Record:
    b = list(boxes) if boxes is not None else [(2, 0.5, 0.5, 0.2, 0.2)]
    return V2Record(
        record_id=record_id,
        source=source,
        image_path=f"/tmp/{source}/{record_id}.jpg",
        sha256=sha256 or f"sha_{record_id}",
        dhash=dhash,
        boxes=b,
        base_stem=record_id if base_stem is None else base_stem,
        clip_key=clip_key,
        width=width,
        height=height,
        group_id=group_id,
        has_litter=any(x[0] == 2 for x in b),
        has_pv=any(x[0] in (0, 1) for x in b),
    )


class TestCanonicalStemAndClipKey:
    def test_canonical_base_stem_strips_rf_and_ext_tags(self) -> None:
        assert (
            canonical_base_stem(
                "/some/dir/000ee925-O_13779_jpg.rf.11dc864cf1b18fd54bc09c6f9b75d909.jpg"
            )
            == "000ee925_o_13779"
        )
        assert (
            canonical_base_stem("Street-Trash--01_PNG.RF.ABCDEF0123.txt")
            == "street_trash_01"
        )
        assert canonical_base_stem("plain_image.webp") == "plain_image"
        assert canonical_base_stem("no_ext_name_jpeg") == "no_ext_name"

    def test_canonical_base_stem_edge_cases(self) -> None:
        assert canonical_base_stem("---.jpg") == ""
        assert canonical_base_stem("file.with.dots.bmp") == "file_with_dots"

    def test_extract_plitter_clip_key(self) -> None:
        assert (
            extract_plitter_clip_key("/data/Ubon_2022_GH010244_216.jpg")
            == "ubon_2022_gh010244"
        )
        assert (
            extract_plitter_clip_key("Bangkok-Road_0001.PNG") == "bangkok_road"
        )
        assert extract_plitter_clip_key("no_frame_num.jpg") == "no_frame_num"


class TestParseYoloOrPolygonLabel:
    def test_valid_bbox_and_polygons(self) -> None:
        text = (
            "0 0.5 0.5 0.2 0.4\n"
            "\n"
            "2 0.1 0.2 0.3 0.2 0.3 0.6\n"  # 7-token triangle
            "3 0.2 0.2 0.6 0.2 0.6 0.8 0.2 0.8\n"  # 9-token square
        )
        boxes, poly_cnt, invalid_cnt = parse_yolo_or_polygon_label(text)
        assert poly_cnt == 2
        assert invalid_cnt == 0
        assert len(boxes) == 3
        assert boxes[0] == (0, 0.5, 0.5, 0.2, 0.4)
        assert boxes[1] == pytest.approx((2, 0.2, 0.4, 0.2, 0.4))
        assert boxes[2] == pytest.approx((3, 0.4, 0.5, 0.4, 0.6))

    def test_polygon_clamps_overshoot(self) -> None:
        text = "1 -0.05 0.2 0.4 0.2 0.4 1.05\n"
        boxes, poly_cnt, invalid_cnt = parse_yolo_or_polygon_label(text)
        assert poly_cnt == 1
        assert invalid_cnt == 0
        assert boxes == [pytest.approx((1, 0.2, 0.6, 0.4, 0.8))]

    @pytest.mark.parametrize(
        "bad_line",
        [
            "-1 0.5 0.5 0.2 0.2",
            "abc 0.5 0.5 0.2 0.2",
            "0 0.5 0.5 0.2",  # 4 tokens
            "0 0.5 0.5 0.2 0.2 0.9",  # 6 tokens
            "0 0.1 0.1 0.2 0.2 0.3 0.3 0.4",  # even token count (8)
            "0 0.5 0.5 0.0 0.2",  # zero width bbox
            "0 1.2 0.5 0.2 0.2",  # cx out of bounds
            "0 nan 0.5 0.2 0.2",
            "0 0.2 0.2 0.2 0.2 0.2 0.2",  # degenerate zero-area polygon
            "0 1.2 0.2 1.3 0.5 1.4 0.8",  # clamped all xs to 1.0 -> zero width
            "0 0.1 inf 0.2 0.2 0.3 0.3",
        ],
    )
    def test_rejects_malformed_degenerate_and_oob(self, bad_line: str) -> None:
        boxes, poly_cnt, invalid_cnt = parse_yolo_or_polygon_label(bad_line)
        assert boxes == []
        assert poly_cnt == 0
        assert invalid_cnt == 1


class TestParseCocoAnnotations:
    def test_coco_conversion_exclusion_and_edge_cases(self, tmp_path: Path) -> None:
        coco = {
            "categories": [
                {"id": 1, "name": "plastic_bottle"},
                {"id": 2, "name": "Trash Bin"},
                {"id": 3, "name": "bin"},
            ],
            "images": [
                {"id": 10, "file_name": "clip1/img1.jpg", "width": 1000, "height": 500},
                {"id": 11, "file_name": "clip1/img2.jpg", "width": 0, "height": 500},
                {"id": 12, "file_name": "clip1/img_empty.jpg", "width": 640, "height": 480},
            ],
            "annotations": [
                # Valid box
                {"id": 1, "image_id": 10, "category_id": 1, "bbox": [100, 50, 200, 100]},
                # Tiny overshoot within 1e-3 -> clamped
                {"id": 2, "image_id": 10, "category_id": 1, "bbox": [-0.5, -0.2, 100.5, 500.5]},
                # Excluded category
                {"id": 3, "image_id": 10, "category_id": 2, "bbox": [10, 10, 50, 50]},
                {"id": 4, "image_id": 10, "category_id": 3, "bbox": [20, 20, 40, 40]},
                # Overshoot > 1e-3 -> invalid
                {"id": 5, "image_id": 10, "category_id": 1, "bbox": [-5.0, 10, 50, 50]},
                {"id": 6, "image_id": 10, "category_id": 1, "bbox": [950, 10, 60, 50]},
                # Degenerate zero width
                {"id": 7, "image_id": 10, "category_id": 1, "bbox": [10, 10, 0, 50]},
                # Missing / invalid image dims
                {"id": 8, "image_id": 11, "category_id": 1, "bbox": [10, 10, 20, 20]},
                # Unknown image_id
                {"id": 9, "image_id": 999, "category_id": 1, "bbox": [10, 10, 20, 20]},
            ],
        }
        coco_path = tmp_path / "annotations.json"
        coco_path.write_text(json.dumps(coco), encoding="utf-8")

        boxes_by_name, stats = parse_coco_annotations(
            coco_path, exclude_category_names={"trash bin", "bin"}
        )

        assert stats["kept_boxes"] == 2
        assert stats["excluded_category_boxes"] == 2
        assert stats["invalid_boxes"] == 5
        assert stats["images_total"] == 3
        assert stats["images_with_boxes"] == 1
        assert "clip1/img_empty.jpg" not in boxes_by_name
        assert boxes_by_name["clip1/img1.jpg"][0] == pytest.approx((2, 0.2, 0.2, 0.2, 0.2))
        assert boxes_by_name["clip1/img1.jpg"][1] == pytest.approx((2, 0.05, 0.5, 0.1, 1.0))


class TestResizeMaxSide:
    def test_no_upscale_when_within_limit(self) -> None:
        img = Image.new("RGB", (800, 600))
        out = resize_max_side(img, max_side=1280)
        assert out.size == (800, 600)

    def test_downscale_preserves_aspect_ratio_landscape_and_portrait(self) -> None:
        landscape = Image.new("RGB", (2560, 1280))
        out_l = resize_max_side(landscape, max_side=1280)
        assert out_l.size == (1280, 640)

        portrait = Image.new("RGB", (1000, 2000))
        out_p = resize_max_side(portrait, max_side=1000)
        assert out_p.size == (500, 1000)

    def test_extreme_aspect_ratio_clamps_min_dimension_to_one(self) -> None:
        thin = Image.new("RGB", (4000, 2))
        out = resize_max_side(thin, max_side=1000)
        assert out.size == (1000, 1)


class TestDeduplicateRfWithinSource:
    def test_keeps_highest_resolution_then_most_boxes(self) -> None:
        r_small = _make_record(
            "r1", source="waste_detection_yolo", base_stem="img_a", width=640, height=480,
            boxes=[(2, 0.5, 0.5, 0.1, 0.1), (2, 0.2, 0.2, 0.1, 0.1)],
        )
        r_big_one = _make_record(
            "r2", source="waste_detection_yolo", base_stem="img_a", width=1280, height=960,
            boxes=[(2, 0.5, 0.5, 0.1, 0.1)],
        )
        r_big_two = _make_record(
            "r3", source="waste_detection_yolo", base_stem="img_a", width=1280, height=960,
            boxes=[(2, 0.5, 0.5, 0.1, 0.1), (2, 0.3, 0.3, 0.1, 0.1)],
        )
        r_other = _make_record(
            "r4", source="waste_detection_yolo", base_stem="img_b", width=640, height=480,
        )

        kept, dropped = deduplicate_rf_within_source([r_small, r_big_one, r_big_two, r_other])
        assert dropped == 2
        assert {r.record_id for r in kept} == {"r3", "r4"}


class TestGlobalDedupAndCluster:
    def test_exact_sha256_and_cross_source_dhash_priority(self) -> None:
        # uavvaste_zenodo > plitterstreet > domestic_trash > waste_detection_yolo
        r_uav = _make_record("uav_1", source="uavvaste_zenodo", sha256="dup_sha", dhash=0xFFFF0000FFFF0000)
        r_dt_sha = _make_record("dt_1", source="domestic_trash", sha256="dup_sha", dhash=0x0000FFFF0000FFFF)

        # Cross-source near-dup (hamming=3 <= 5): plitterstreet beats waste_detection_yolo
        r_pl = _make_record("pl_1", source="plitterstreet", sha256="sha_pl1", dhash=0b10101010, clip_key="clip1")
        r_wy_near = _make_record("wy_1", source="waste_detection_yolo", sha256="sha_wy1", dhash=0b10101101)
        # Hamming=6 > 5 -> kept
        r_wy_far = _make_record("wy_2", source="waste_detection_yolo", sha256="sha_wy2", dhash=0b10101010 ^ 0b111111)

        surviving, stats = global_dedup_and_cluster(
            [r_wy_near, r_dt_sha, r_uav, r_wy_far, r_pl], max_hamming=5
        )
        kept_ids = {r.record_id for r in surviving}
        assert kept_ids == {"uav_1", "pl_1", "wy_2"}
        assert stats["dropped_exact_sha256"] == 1
        assert stats["dropped_cross_source_dhash"] == 1

    def test_same_source_groups_dhash_stem_and_clip_key(self) -> None:
        r1 = _make_record("pl_1", source="plitterstreet", dhash=0x0000000000000000, base_stem="a", clip_key="c1")
        r2 = _make_record("pl_2", source="plitterstreet", dhash=0x00FF00FF00FF00FF, base_stem="b", clip_key="c1")
        r3 = _make_record("dt_1", source="domestic_trash", dhash=0xFFFF0000FFFF0000, base_stem="same_stem")
        r4 = _make_record("dt_2", source="domestic_trash", dhash=0x0000FFFF0000FFFF, base_stem="same_stem")
        r5 = _make_record("dt_3", source="domestic_trash", dhash=0xFFFF0000FFFF0003, base_stem="other_stem")

        surviving, stats = global_dedup_and_cluster([r1, r2, r3, r4, r5], max_hamming=5)
        assert len(surviving) == 5
        assert r1.group_id == r2.group_id
        assert r3.group_id == r4.group_id == r5.group_id
        assert r1.group_id != r3.group_id
        assert stats["near_dup_groups_merged"] == 2
        assert stats["total_groups"] == 2

    def test_lsh_matches_bruteforce_for_hamming_le_5(self) -> None:
        rng = random.Random(123)
        base_hashes = [rng.getrandbits(64) for _ in range(40)]
        records: list[V2Record] = []
        # Inject random <=5-bit flips across different sources and same sources
        for i, h in enumerate(base_hashes):
            src = SOURCE_PRIORITY[i % 4]
            records.append(
                _make_record(f"b_{i:02d}", source=src, sha256=f"sha_b_{i}", dhash=h, base_stem=f"stem_b_{i}")
            )
            flips = rng.sample(range(64), k=rng.randint(0, 5))
            h2 = h
            for bit in flips:
                h2 ^= 1 << bit
            src2 = SOURCE_PRIORITY[(i + 1) % 4]
            records.append(
                _make_record(f"m_{i:02d}", source=src2, sha256=f"sha_m_{i}", dhash=h2, base_stem=f"stem_m_{i}")
            )

        # Brute-force reference for cross-source drops
        prio = {s: idx for idx, s in enumerate(SOURCE_PRIORITY)}
        ordered = sorted(records, key=lambda r: (prio[r.source], r.source, r.record_id))
        bf_dropped = [False] * len(ordered)
        for i in range(len(ordered)):
            if bf_dropped[i]:
                continue
            for j in range(i + 1, len(ordered)):
                if bf_dropped[j] or ordered[j].source == ordered[i].source:
                    continue
                if hamming_distance(ordered[i].dhash, ordered[j].dhash) <= 5:
                    bf_dropped[j] = True
        bf_kept_ids = {r.record_id for idx, r in enumerate(ordered) if not bf_dropped[idx]}

        surviving, _ = global_dedup_and_cluster(records, max_hamming=5)
        assert {r.record_id for r in surviving} == bf_kept_ids


class TestSampling:
    def test_sample_by_small_object_priority(self) -> None:
        recs = [
            _make_record(f"big_{i}", boxes=[(2, 0.5, 0.5, 0.8, 0.8)]) for i in range(10)
        ] + [
            _make_record(f"small_{i}", boxes=[(2, 0.5, 0.5, 0.02, 0.02)]) for i in range(7)
        ]
        sampled = sample_by_small_object_priority(recs, cap=10, seed=42)
        assert len(sampled) == 10
        assert len({r.record_id for r in sampled}) == 10
        # Top 70% = 7 must include all 7 small-object records
        small_count = sum(1 for r in sampled if r.record_id.startswith("small_"))
        assert small_count == 7

        # No-op if len <= cap
        assert len(sample_by_small_object_priority(recs, cap=50)) == 17

    def test_sample_plitter_across_clips(self) -> None:
        recs = []
        for clip in ("clip_a", "clip_b", "clip_c"):
            for frame in range(1, 11):
                recs.append(
                    V2Record(
                        record_id=f"{clip}_{frame:02d}",
                        source="plitterstreet",
                        image_path=f"/tmp/{clip}_{frame}.jpg",
                        sha256=f"sha_{clip}_{frame}",
                        dhash=frame,
                        boxes=[(2, 0.5, 0.5, 0.1, 0.1)],
                        base_stem=f"{clip}_{frame}",
                        clip_key=clip,
                        has_litter=True,
                    )
                )
        sampled = sample_plitter_across_clips(recs, cap=9, seed=42)
        assert len(sampled) == 9
        # Every clip is represented evenly (3 each)
        by_clip = {c: [r for r in sampled if r.clip_key == c] for c in ("clip_a", "clip_b", "clip_c")}
        assert all(len(v) == 3 for v in by_clip.values())

        # Case when num_clips > cap
        many_clips = [
            _make_record(f"mc_{i}", source="plitterstreet", clip_key=f"c_{i}")
            for i in range(12)
        ]
        sampled_mc = sample_plitter_across_clips(many_clips, cap=5, seed=42)
        assert len(sampled_mc) == 5
        assert len({r.clip_key for r in sampled_mc}) == 5


class TestSplitAndVerifyNoLeakageV2:
    def test_stratified_split_and_verify_passes_clean(self) -> None:
        recs = []
        for i in range(10):
            recs.append(
                _make_record(
                    f"dt_{i}", source="domestic_trash", group_id=f"dt_g{i}", base_stem=f"dt_{i}"
                )
            )
            recs.append(
                _make_record(
                    f"pl_{i}",
                    source="plitterstreet",
                    group_id=f"pl_g{i}",
                    base_stem=f"pl_{i}",
                    clip_key=f"clip_{i}",
                )
            )
        splits = stratified_group_split_v2(recs, ratios=(0.8, 0.1, 0.1), seed=42)
        assert len(splits["val"]) >= 2
        assert len(splits["test"]) >= 2
        verify_no_leakage_v2(splits)

    def test_verify_raises_on_sha_group_stem_clip_and_box(self) -> None:
        # 1. SHA256 leakage
        r_a = _make_record("a", sha256="same", group_id="g1", base_stem="s1")
        r_b = _make_record("b", sha256="same", group_id="g2", base_stem="s2")
        with pytest.raises(AssertionError, match="SHA256"):
            verify_no_leakage_v2({"train": [r_a], "val": [r_b], "test": []})

        # 2. Group leakage
        r_a = _make_record("a", sha256="s1", group_id="g_same", base_stem="st1")
        r_b = _make_record("b", sha256="s2", group_id="g_same", base_stem="st2")
        with pytest.raises(AssertionError, match="Group"):
            verify_no_leakage_v2({"train": [r_a], "val": [r_b], "test": []})

        # 3. Base stem leakage within source
        r_a = _make_record("a", source="waste_detection_yolo", sha256="s1", group_id="g1", base_stem="dup_stem")
        r_b = _make_record("b", source="waste_detection_yolo", sha256="s2", group_id="g2", base_stem="dup_stem")
        with pytest.raises(AssertionError, match="Base stem"):
            verify_no_leakage_v2({"train": [r_a], "val": [], "test": [r_b]})

        # 4. PLitterStreet clip_key leakage
        r_a = _make_record("a", source="plitterstreet", sha256="s1", group_id="g1", base_stem="st1", clip_key="clip_x")
        r_b = _make_record("b", source="plitterstreet", sha256="s2", group_id="g2", base_stem="st2", clip_key="clip_x")
        with pytest.raises(AssertionError, match="clip_key"):
            verify_no_leakage_v2({"train": [r_a], "val": [r_b], "test": []})

        # 5. Invalid box (class id / out of bounds)
        r_bad_cls = _make_record("bad1", group_id="g1", boxes=[(5, 0.5, 0.5, 0.2, 0.2)])
        with pytest.raises(AssertionError, match="Invalid class_id"):
            verify_no_leakage_v2({"train": [r_bad_cls], "val": [], "test": []})

        r_bad_box = _make_record("bad2", group_id="g2", boxes=[(2, 1.1, 0.5, 0.2, 0.2)])
        with pytest.raises(AssertionError, match="Out-of-bounds"):
            verify_no_leakage_v2({"train": [r_bad_box], "val": [], "test": []})
