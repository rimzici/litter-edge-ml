#!/usr/bin/env bash
set -euo pipefail

# Jetson Orin Nano TensorRT FP16 + INT8 compilation template
ONNX_PATH="${1:-/Volumes/T7/hobbies/litter-edge-ml/exports/best.onnx}"
IMGSZ="${IMGSZ:-640}"
CALIB_DIR="${CALIB_DIR:-/Volumes/T7/hobbies/litter-edge-ml/exports/int8_calib_600}"
OUT_DIR="${OUT_DIR:-/Volumes/T7/hobbies/litter-edge-ml/exports}"

echo "[1/2] Building FP16 TensorRT engine..."
trtexec \
  --onnx="$ONNX_PATH" \
  --saveEngine="$OUT_DIR/yolo26n_litter_fp16_${IMGSZ}.engine" \
  --fp16 \
  --shapes="images:1x3x${IMGSZ}x${IMGSZ}" \
  --memPoolSize=workspace:2048MiB

echo "[2/2] Building INT8 TensorRT engine (with FP16 fallback)..."
# Note: Generate/supply an INT8 calibration cache via TensorRT IInt8EntropyCalibrator2
# pointing to the JPEG calibration images in: $CALIB_DIR
trtexec \
  --onnx="$ONNX_PATH" \
  --saveEngine="$OUT_DIR/yolo26n_litter_int8_${IMGSZ}.engine" \
  --int8 \
  --fp16 \
  --calib="$OUT_DIR/int8_calib_${IMGSZ}.cache" \
  --shapes="images:1x3x${IMGSZ}x${IMGSZ}" \
  --memPoolSize=workspace:2048MiB
