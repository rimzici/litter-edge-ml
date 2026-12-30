#!/usr/bin/env bash
set -euo pipefail

# Raspberry Pi 5 + Hailo AI HAT+ (Hailo-8 / Hailo-8L) DFC compilation template
ONNX_PATH="${1:-/Volumes/T7/hobbies/litter-edge-ml/exports/best.onnx}"
HW_ARCH="${HW_ARCH:-hailo8l}"   # Use 'hailo8' for 26 TOPS AI HAT+ or 'hailo8l' for 13 TOPS
IMGSZ="${IMGSZ:-640}"
CALIB_DIR="${CALIB_DIR:-/Volumes/T7/hobbies/litter-edge-ml/exports/int8_calib_v6_1024}"
OUT_DIR="${OUT_DIR:-/Volumes/T7/hobbies/litter-edge-ml/exports}"
MODEL_NAME="${MODEL_NAME:-$(basename "$ONNX_PATH" .onnx)_${IMGSZ}}"

echo "[1/3] Parsing ONNX to Hailo HAR ($HW_ARCH)..."
hailo parser onnx "$ONNX_PATH" \
  --hw-arch "$HW_ARCH" \
  --net-name "$MODEL_NAME" \
  --tensor-shapes "images=[1,3,${IMGSZ},${IMGSZ}]" \
  --output-har-path "$OUT_DIR/${MODEL_NAME}.har"

echo "[2/3] Optimizing & quantizing INT8 model with calibration set ($CALIB_DIR)..."
hailo optimize "$OUT_DIR/${MODEL_NAME}.har" \
  --hw-arch "$HW_ARCH" \
  --calib-set-path "$CALIB_DIR" \
  --output-har-path "$OUT_DIR/${MODEL_NAME}_quantized.har"

echo "[3/3] Compiling HEF binary..."
hailo compiler "$OUT_DIR/${MODEL_NAME}_quantized.har" \
  --hw-arch "$HW_ARCH" \
  --output-dir "$OUT_DIR"
