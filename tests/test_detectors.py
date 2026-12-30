"""Unit and integration tests for pluggable detector adapters and unified training CLI."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.detectors import (
    BaseDetector,
    PredBox,
    TrainConfig,
    create_detector,
    list_backends,
    list_model_profiles,
    load_model_profile,
    load_model_registry,
    register_detector,
    resolve_backend,
)
from scripts.detectors.onnx_adapter import (
    ONNXDetector,
    decode_onnx_auto,
    decode_onnx_detr_outputs,
    decode_onnx_e2e_output,
    preprocess_detr_image,
)
from scripts.detectors.rfdetr_adapter import EDGE_ROBUST_RFDETR_AUG_CONFIG, RFDETRDetector
from scripts.eval_inference_tuning import _run_mode_on_weights
from scripts.eval_quality_stress import evaluate_profile
from scripts.live_litter_detector import main as live_main
from scripts.predict_tiled import run_tiled_predict
from scripts.train_detector import main as train_main


class _StubDetector(BaseDetector):
    """Minimal drop-in detector returning deterministic person + litter boxes."""

    backend_name = "stub_test"

    def predict_batch(
        self,
        images: list[Any],
        *,
        imgsz: int = 640,
        conf: float = 0.25,
        iou: float = 0.45,
        augment: bool = False,
    ) -> list[list[PredBox]]:
        out: list[list[PredBox]] = []
        for _ in images:
            out.append(
                [
                    (0, 80.0, 40.0, 150.0, 210.0, 0.92),
                    (2, 120.0, 190.0, 145.0, 215.0, 0.85),
                ]
            )
        return out


class TestRegistryAndResolution:
    def test_builtin_backends_registered_and_auto_resolved(self) -> None:
        backends = list_backends()
        assert "ultralytics" in backends
        assert "onnx" in backends
        assert "rfdetr" in backends

        assert resolve_backend("model.onnx", "auto") == "onnx"
        assert resolve_backend("experiments/foo/best.onnx", "auto") == "onnx"
        assert resolve_backend("rfdetr-nano", "auto") == "rfdetr"
        assert resolve_backend("rf-detr-small", "auto") == "rfdetr"
        assert resolve_backend("models/yolo26n.pt", "auto") == "ultralytics"
        assert resolve_backend("custom.pt", "onnx") == "onnx"

        with pytest.raises(ValueError, match="Unknown detector backend"):
            resolve_backend("model.pt", "nonexistent_backend")

    def test_yaml_model_registry_profiles_and_filtering(self) -> None:
        reg = load_model_registry()
        assert "profiles" in reg
        all_profiles = list_model_profiles()
        assert "rfdetr_small_512" in all_profiles
        assert "yolox_s_hailo_v6" in all_profiles

        active_jetson = list_model_profiles(target="jetson_orin_nano", status="active")
        assert active_jetson == [
            "rfdetr_nano_384_robust",
            "rfdetr_small_512",
            "yolox_s_hailo_v6",
        ]

        hailo_active = list_model_profiles(target="rpi5_hailo10h", status="active")
        assert hailo_active == ["yolox_s_hailo_v6"]

        flagship = load_model_profile("rfdetr_small_512")
        assert flagship["license"] == "Apache-2.0"
        assert flagship["imgsz"] == 512

        with pytest.raises(KeyError, match="Unknown model profile"):
            load_model_profile("does_not_exist")


class TestDropInCustomDetectorAcrossPipeline:
    def test_stub_detector_runs_quality_stress_tiled_and_inference_tuning(
        self, tmp_path: Path
    ) -> None:
        img_path = tmp_path / "taco_kaggle_001.jpg"
        Image.fromarray(np.full((240, 320, 3), 120, dtype=np.uint8), mode="RGB").save(img_path)

        detector = _StubDetector("stub.weights", device="cpu")
        gt_boxes = [
            (0, 80.0, 40.0, 150.0, 210.0),
            (2, 120.0, 190.0, 145.0, 215.0),
        ]

        # 1. eval_quality_stress.evaluate_profile
        samples = [("taco_kaggle_001", img_path, gt_boxes, 320, 240)]
        stress_res = evaluate_profile(
            model=detector,
            samples=samples,
            profile="clean",
            imgsz=320,
            conf=0.05,
            eval_conf=0.25,
            device="cpu",
            seed=42,
            batch_size=2,
        )
        assert stress_res["per_class"]["person"]["AP50"] == pytest.approx(1.0)
        assert stress_res["per_class"]["litter"]["AP50"] == pytest.approx(1.0)

        # 2. predict_tiled.run_tiled_predict
        pil_img = Image.open(img_path).convert("RGB")
        tiled_dets = run_tiled_predict(
            model=detector,
            image=pil_img,
            grid=(1, 1),
            imgsz=320,
            conf=0.25,
            device="cpu",
        )
        assert len(tiled_dets) == 2
        assert {d[0] for d in tiled_dets} == {0, 2}

        # 3. eval_inference_tuning._run_mode_on_weights
        mode_res = _run_mode_on_weights(
            model=detector,
            mode="single640",
            records=[("taco_kaggle_001", img_path, 320, 240)],
            gt_by_img={"taco_kaggle_001": gt_boxes},
            img_sizes={"taco_kaggle_001": (320, 240)},
            device="cpu",
            tile_sources={"taco_kaggle"},
            max_images=None,
            iou_nms=0.55,
        )
        assert mode_res["status"] == "ok"
        assert mode_res["overall"]["person"]["ap50"] == pytest.approx(1.0)
        assert mode_res["overall"]["litter"]["ap50"] == pytest.approx(1.0)

    def test_custom_registered_detector_runs_live_pipeline_with_fallback_tracker(
        self, tmp_path: Path
    ) -> None:
        video_path = tmp_path / "drop.mp4"
        w, h, fps = 320, 240, 10.0
        writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        for idx in range(35):
            writer.write(np.full((h, w, 3), 30 + (idx % 10), dtype=np.uint8))
        writer.release()

        frame_counter = {"n": 0}

        @register_detector("mock_non_yolo_live")
        class _MockNonYoloLive(BaseDetector):
            def predict_batch(
                self,
                images: list[Any],
                *,
                imgsz: int = 640,
                conf: float = 0.25,
                iou: float = 0.45,
                augment: bool = False,
            ) -> list[list[PredBox]]:
                idx = frame_counter["n"]
                frame_counter["n"] += 1
                # Warmup (first 10 frames = 1.0s): empty scene
                if idx < 10:
                    return [[] for _ in images]
                return [
                    [
                        (0, 80.0, 40.0, 150.0, 210.0, 0.92),
                        (2, 120.0, 190.0, 145.0, 215.0, 0.85),
                    ]
                    for _ in images
                ]

        rec_root = tmp_path / "live_rec"
        rc = live_main(
            [
                "--backend",
                "mock_non_yolo_live",
                "--model",
                "mock_weights.bin",
                "--source",
                str(video_path),
                "--warmup-sec",
                "1.0",
                "--tier1-sec",
                "1.5",
                "--tier2-sec",
                "5.0",
                "--device",
                "cpu",
                "--record-dir",
                str(rec_root),
                "--no-display",
            ]
        )
        assert rc == 0
        sessions = list(rec_root.glob("session_*"))
        assert len(sessions) == 1
        events = [
            json.loads(ln)
            for ln in (sessions[0] / "events.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        assert len(events) == 1
        assert events[0]["tier"] == "TIER1_LITTER_DROPPED"


class TestONNXAdapter:
    def test_decode_onnx_e2e_and_auto_dispatch(self) -> None:
        # E2E format (1, N, 6): [x1, y1, x2, y2, conf, cls]
        e2e_raw = np.array(
            [
                [
                    [100.0, 100.0, 180.0, 220.0, 0.91, 0.0],
                    [300.0, 300.0, 340.0, 340.0, 0.12, 2.0],  # below conf
                    [200.0, 260.0, 250.0, 310.0, 0.77, 2.0],
                ]
            ],
            dtype=np.float32,
        )
        dets = decode_onnx_e2e_output(e2e_raw, orig_w=640, orig_h=640, imgsz=640, conf_thresh=0.25)
        assert len(dets) == 2
        assert dets[0][0] == 0 and dets[0][5] == pytest.approx(0.91)
        assert dets[1][0] == 2 and dets[1][5] == pytest.approx(0.77)

        auto_e2e = decode_onnx_auto(e2e_raw, orig_w=640, orig_h=640, imgsz=640, conf_thresh=0.25)
        assert auto_e2e == dets

        # YOLO format (1, 7, 2)
        yolo_raw = np.zeros((1, 7, 2), dtype=np.float32)
        yolo_raw[0, :, 0] = [100.0, 100.0, 40.0, 60.0, 0.88, 0.01, 0.01]
        auto_yolo = decode_onnx_auto(yolo_raw, orig_w=640, orig_h=640, imgsz=640, conf_thresh=0.25)
        assert len(auto_yolo) == 1
        assert auto_yolo[0][0] == 0

    def test_onnx_detector_predict_batch_mocked_session(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class _FakeMeta:
            def __init__(self, name: str, shape: list[int]) -> None:
                self.name = name
                self.shape = shape

        class _FakeSession:
            def __init__(self, _path: str, providers: list[str]) -> None:
                self.providers = providers

            def get_inputs(self) -> list[_FakeMeta]:
                return [_FakeMeta("images", [1, 3, 640, 640])]

            def get_outputs(self) -> list[_FakeMeta]:
                return [_FakeMeta("output0", [1, 2, 6])]

            def run(self, _outs: list[str], _feed: dict[str, Any]) -> list[np.ndarray]:
                return [
                    np.array(
                        [[[50.0, 60.0, 150.0, 200.0, 0.90, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]],
                        dtype=np.float32,
                    )
                ]

        fake_ort = types.ModuleType("onnxruntime")
        fake_ort.InferenceSession = _FakeSession  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

        det = ONNXDetector("dummy.onnx", device="cpu")
        batch = det.predict_batch([np.zeros((640, 640, 3), dtype=np.uint8)], conf=0.25)
        assert len(batch) == 1
        assert len(batch[0]) == 1
        assert batch[0][0][0] == 0

    def test_decode_onnx_detr_outputs_and_validation(self) -> None:
        # 2 queries, 4 logits (3 classes + 1 bg)
        boxes = np.array(
            [[[0.5, 0.5, 0.2, 0.4], [0.0, 0.9, 0.4, 0.4]]], dtype=np.float32
        )
        logits = np.array(
            [[[-5.0, -5.0, 3.0, -10.0], [2.0, -5.0, -5.0, -10.0]]], dtype=np.float32
        )
        dets = decode_onnx_detr_outputs(boxes, logits, orig_w=1000, orig_h=500, conf_thresh=0.25)
        assert len(dets) == 2
        # Query 0 class 2 has higher logit (3.0) -> score sigmoid(3.0) ~= 0.9526
        assert dets[0][0] == 2
        assert dets[0][1] == pytest.approx(400.0)
        assert dets[0][2] == pytest.approx(150.0)
        assert dets[0][3] == pytest.approx(600.0)
        assert dets[0][4] == pytest.approx(350.0)
        assert dets[0][5] == pytest.approx(1.0 / (1.0 + np.exp(-3.0)), rel=1e-4)
        # Query 1 class 0 clips x1 to 0.0 and y2 to 500.0
        assert dets[1][0] == 0
        assert dets[1][1] == pytest.approx(0.0)
        assert dets[1][4] == pytest.approx(500.0)

        # Threshold filtering
        strict = decode_onnx_detr_outputs(boxes, logits, orig_w=1000, orig_h=500, conf_thresh=0.90)
        assert len(strict) == 1 and strict[0][0] == 2

        # Invalid shapes
        with pytest.raises(ValueError, match="DETR boxes shape"):
            decode_onnx_detr_outputs(np.zeros((1, 2, 6), dtype=np.float32), logits, 100, 100)
        with pytest.raises(ValueError, match="DETR logits shape"):
            decode_onnx_detr_outputs(boxes, np.zeros((1, 3, 4), dtype=np.float32), 100, 100)

        blob = preprocess_detr_image(np.zeros((120, 200, 3), dtype=np.uint8), imgsz=384)
        assert blob.shape == (1, 3, 384, 384)
        assert blob.dtype == np.float32

    def test_onnx_detector_auto_dispatches_detr_two_output(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class _FakeMeta:
            def __init__(self, name: str, shape: list[int]) -> None:
                self.name = name
                self.shape = shape

        class _FakeDetrSession:
            def __init__(self, _path: str, providers: list[str]) -> None:
                self.providers = providers

            def get_inputs(self) -> list[_FakeMeta]:
                return [_FakeMeta("input", [1, 3, 384, 384])]

            def get_outputs(self) -> list[_FakeMeta]:
                return [
                    _FakeMeta("dets", [1, 2, 4]),
                    _FakeMeta("labels", [1, 2, 4]),
                ]

            def run(self, outs: list[str], feed: dict[str, Any]) -> list[np.ndarray]:
                assert outs == ["dets", "labels"]
                assert feed["input"].shape == (1, 3, 384, 384)
                return [
                    np.array([[[0.5, 0.5, 0.2, 0.2], [0.1, 0.1, 0.1, 0.1]]], dtype=np.float32),
                    np.array([[[-4.0, 2.5, -4.0, -9.0], [-4.0, -4.0, -4.0, -9.0]]], dtype=np.float32),
                ]

        fake_ort = types.ModuleType("onnxruntime")
        fake_ort.InferenceSession = _FakeDetrSession  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

        det = ONNXDetector("dummy_detr.onnx", device="cpu")
        batch = det.predict_batch([np.zeros((200, 400, 3), dtype=np.uint8)], conf=0.25)
        assert len(batch) == 1
        assert len(batch[0]) == 1
        assert batch[0][0][0] == 1
        assert batch[0][0][1] == pytest.approx(160.0)
        assert batch[0][0][2] == pytest.approx(80.0)


class TestRFDETRAdapter:
    def test_rfdetr_edge_robust_aug_config_instantiates_in_albumentations(self) -> None:
        import albumentations as A

        assert "HorizontalFlip" in EDGE_ROBUST_RFDETR_AUG_CONFIG
        assert "ToGray" in EDGE_ROBUST_RFDETR_AUG_CONFIG
        transforms = []
        for name, params in EDGE_ROBUST_RFDETR_AUG_CONFIG.items():
            cls = getattr(A, name)
            transforms.append(cls(**params))
        pipe = A.Compose(
            transforms,
            bbox_params=A.BboxParams(format="pascal_voc", label_fields=["labels"]),
        )
        img = np.zeros((384, 384, 3), dtype=np.uint8)
        out = pipe(image=img, bboxes=[[40, 50, 120, 140]], labels=[2])
        assert out["image"].shape == (384, 384, 3)

    def test_rfdetr_infer_variant_from_training_config(self, tmp_path: Path) -> None:
        exp_dir = tmp_path / "exp_custom"
        weights_dir = exp_dir / "weights"
        weights_dir.mkdir(parents=True)
        ckpt_direct = exp_dir / "checkpoint_best_total.pth"
        ckpt_nested = weights_dir / "best.pth"
        ckpt_direct.write_bytes(b"")
        ckpt_nested.write_bytes(b"")
        (exp_dir / "training_config.json").write_text(
            json.dumps(
                {
                    "model_config": {"model_name": "RFDETRNano"},
                    "model_config_type": "RFDETRNanoConfig",
                    "num_classes": 3,
                }
            ),
            encoding="utf-8",
        )
        assert RFDETRDetector(ckpt_direct, device="cpu")._infer_variant() == "RFDETRNano"
        assert RFDETRDetector(ckpt_nested, device="cpu")._infer_variant() == "RFDETRNano"

        # Falls back to model_config_type when model_name is absent
        (exp_dir / "training_config.json").write_text(
            json.dumps({"model_config_type": "RFDETRSmallConfig", "num_classes": 3}),
            encoding="utf-8",
        )
        assert RFDETRDetector(ckpt_nested, device="cpu")._infer_variant() == "RFDETRSmall"

    def test_rfdetr_missing_package_raises_helpful_importerror(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(sys.modules, "rfdetr", None)  # type: ignore[arg-type]
        det = RFDETRDetector("rfdetr-nano", device="cpu")
        with pytest.raises(ImportError, match="pip install rfdetr"):
            det.predict_batch([np.zeros((64, 64, 3), dtype=np.uint8)])

    def test_rfdetr_predict_and_train_auto_exports_coco(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Build minimal 1-image YOLO dataset
        img_dir = tmp_path / "ds" / "images" / "train"
        lbl_dir = tmp_path / "ds" / "labels" / "train"
        img_dir.mkdir(parents=True)
        lbl_dir.mkdir(parents=True)
        Image.fromarray(np.zeros((100, 100, 3), dtype=np.uint8), mode="RGB").save(img_dir / "a.jpg")
        (lbl_dir / "a.txt").write_text("2 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        yaml_path = tmp_path / "ds" / "data.yaml"
        yaml_path.write_text(
            f"path: {tmp_path / 'ds'}\ntrain: images/train\nnames:\n  0: person\n  1: vehicle\n  2: litter\n",
            encoding="utf-8",
        )

        trained_calls: list[dict[str, Any]] = []

        class _FakeDet:
            xyxy = np.array([[10.0, 20.0, 40.0, 60.0]], dtype=np.float32)
            class_id = np.array([2], dtype=np.int32)
            confidence = np.array([0.88], dtype=np.float32)

        class _FakeRFDETRNano:
            def __init__(self, **_kwargs: Any) -> None:
                pass

            def predict(self, _img: Any, threshold: float = 0.25) -> _FakeDet:
                return _FakeDet()

            def train(self, **kwargs: Any) -> None:
                trained_calls.append(kwargs)

            def export(self) -> None:
                pass

        fake_mod = types.ModuleType("rfdetr")
        fake_mod.RFDETRNano = _FakeRFDETRNano  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "rfdetr", fake_mod)

        det = create_detector("rfdetr-nano", backend="auto", device="cpu")
        preds = det.predict_one(Image.new("RGB", (100, 100)))
        assert len(preds) == 1 and preds[0][0] == 2

        cfg = TrainConfig(
            model="rfdetr-nano",
            data=str(yaml_path),
            project=str(tmp_path / "exp"),
            name="run_rfdetr",
            epochs=2,
            batch=4,
            lr0=1e-4,
        )
        det.train(cfg)
        assert len(trained_calls) == 1
        exported_dir = Path(trained_calls[0]["dataset_dir"])
        assert (exported_dir / "train" / "_annotations.coco.json").is_file()


class TestTrainDetectorCLI:
    def test_dry_run_auto_and_validation_errors(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        rc = train_main(
            [
                "--model",
                "rfdetr-nano",
                "--data",
                "configs/dataset_v6.yaml",
                "--name",
                "test_rfdetr",
                "--project",
                "/Volumes/T7/hobbies/litter-edge-ml/experiments",
                "--dry-run",
            ]
        )
        assert rc == 0
        out = capsys.readouterr().out
        assert "backend=rfdetr" in out

        with pytest.raises(ValueError, match="Unknown detector backend"):
            train_main(
                [
                    "--backend",
                    "unknown_x",
                    "--model",
                    "foo.pt",
                    "--data",
                    "configs/dataset_v6.yaml",
                    "--name",
                    "bad",
                    "--dry-run",
                ]
            )

        with pytest.raises(ValueError, match="absolute path"):
            train_main(
                [
                    "--model",
                    "yolo26n.pt",
                    "--data",
                    "configs/dataset_v6.yaml",
                    "--name",
                    "bad",
                    "--project",
                    "relative/experiments",
                    "--dry-run",
                ]
            )
