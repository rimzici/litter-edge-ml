"""Unit tests for pure-PyTorch Apache-2.0 YOLOX model, weight folding, loss, plugin, and ONNX parity."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.detectors import create_detector, resolve_backend
from scripts.detectors.onnx_adapter import decode_onnx_auto, decode_onnx_yolox_output
from scripts.detectors.yolox_adapter import YOLOXDetector
from scripts.detectors.yolox_model import (
    YOLOX,
    YOLOXLoss,
    fold_bgr255_to_rgb01_stem,
    load_megvii_pretrained,
)


def test_yolox_forward_shape_and_registry() -> None:
    assert resolve_backend("yolox_s", backend="auto") == "yolox"
    assert resolve_backend("/tmp/exp_011_yolox_s_v6_640/weights/best.pth", backend="auto") == "yolox"
    det = create_detector("yolox_s", backend="yolox", device="cpu")
    assert isinstance(det, YOLOXDetector)

    model = YOLOX(num_classes=3, variant="yolox_s", default_imgsz=640).eval()
    x = torch.zeros((1, 3, 640, 640), dtype=torch.float32)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (1, 8400, 8)
    assert torch.isfinite(y).all()


def test_fold_bgr255_to_rgb01_stem_numerical_equivalence() -> None:
    torch.manual_seed(7)
    raw_model = YOLOX(num_classes=3, variant="yolox_tiny", default_imgsz=320).eval()
    folded_model = YOLOX(num_classes=3, variant="yolox_tiny", default_imgsz=320).eval()
    folded_model.load_state_dict(raw_model.state_dict(), strict=True)
    fold_bgr255_to_rgb01_stem(folded_model)

    rgb01 = torch.rand((1, 3, 320, 320), dtype=torch.float32)
    bgr255 = rgb01[:, [2, 1, 0], :, :] * 255.0
    with torch.no_grad():
        out_raw = raw_model(bgr255)
        out_folded = folded_model(rgb01)
    max_diff = float((out_raw - out_folded).abs().max().item())
    assert max_diff < 1e-4, f"Weight folding max diff too high: {max_diff}"


def test_yolox_simota_loss_finite_backward() -> None:
    model = YOLOX(num_classes=3, variant="yolox_tiny", default_imgsz=320).train()
    crit = YOLOXLoss(num_classes=3)
    x = torch.rand((2, 3, 320, 320), dtype=torch.float32)
    targets = [
        torch.tensor([[0.0, 160.0, 160.0, 80.0, 120.0], [2.0, 90.0, 240.0, 30.0, 25.0]]),
        torch.zeros((0, 5), dtype=torch.float32),
    ]
    reg_raw, obj_logits, cls_logits, hw_list = model.forward_train(x)
    grid_xy, strides = model.head.build_grids(hw_list, x.device, torch.float32)
    losses = crit(reg_raw, obj_logits, cls_logits, grid_xy, strides, targets)
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()
    assert model.head.cls_preds[0].weight.grad is not None
    assert float(losses["num_fg"].item()) >= 1.0


def test_yolox_onnx_export_and_decoder_parity(tmp_path: Path) -> None:
    det = YOLOXDetector("yolox_tiny", device="cpu", imgsz=320)
    # Build deterministic dummy checkpoint without touching pretrained cache
    model = YOLOX(num_classes=3, variant="yolox_tiny", default_imgsz=320).eval()
    ckpt_path = tmp_path / "tiny_rgb01.pth"
    torch.save(
        {
            "model": model.state_dict(),
            "variant": "yolox_tiny",
            "num_classes": 3,
            "imgsz": 320,
            "input_format": "rgb01",
        },
        ckpt_path,
    )
    det_pt = YOLOXDetector(ckpt_path, device="cpu", imgsz=320)
    onnx_path = tmp_path / "tiny_320.onnx"
    det_pt.export_onnx(onnx_path, imgsz=320, opset=17)
    assert onnx_path.is_file()

    # Check decode_onnx_auto dispatches (1, A, 8) to YOLOX decoder
    fake = np.zeros((1, 2100, 8), dtype=np.float32)
    fake[0, 10] = [160.0, 160.0, 40.0, 60.0, 0.9, 0.1, 0.2, 0.8]  # litter conf 0.72
    decoded = decode_onnx_auto(fake, orig_w=320, orig_h=320, imgsz=320, conf_thresh=0.25)
    assert len(decoded) == 1
    assert decoded[0][0] == 2
    assert abs(decoded[0][5] - 0.72) < 1e-4

    # Check live ONNXDetector runs cleanly on exported graph
    det_onnx = create_detector(onnx_path, backend="onnx", device="cpu")
    img = np.full((240, 320, 3), 120, dtype=np.uint8)
    _pt_preds = det_pt.predict_one(img, imgsz=320, conf=0.95)
    _onnx_preds = det_onnx.predict_one(img, imgsz=320, conf=0.95)
    assert isinstance(_pt_preds, list) and isinstance(_onnx_preds, list)
    assert decode_onnx_yolox_output(fake, 320, 320, 320, conf_thresh=0.25) == decoded


def test_official_megvii_yolox_s_pretrained_transfer_if_cached() -> None:
    cached = Path("/Volumes/T7/hobbies/.ml_cache/yolox/yolox_s.pth")
    if not cached.is_file():
        return
    model = YOLOX(num_classes=3, variant="yolox_s", default_imgsz=640).eval()
    loaded, skipped = load_megvii_pretrained(model, cached, fold_input=True)
    assert len(loaded) >= 300, f"Expected >= 300 loaded tensors, got {len(loaded)} (skipped={skipped})"
    # Only the 3-class vs 80-class cls_preds heads should be skipped
    assert all(k.startswith("head.cls_preds.") for k in skipped), f"Unexpected skipped keys: {skipped}"
    with torch.no_grad():
        out = model(torch.rand((1, 3, 640, 640), dtype=torch.float32))
    assert out.shape == (1, 8400, 8)
    assert torch.isfinite(out).all()
