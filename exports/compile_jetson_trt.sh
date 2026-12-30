#!/usr/bin/env bash
set -euo pipefail

# Jetson Orin Nano TensorRT FP16 + INT8 compilation template
# Set INPUT_NAME="input" for RF-DETR ONNX models or INPUT_NAME="images" for YOLO ONNX models.
ONNX_PATH="${1:-/Volumes/T7/hobbies/litter-edge-ml/exports/best.onnx}"
IMGSZ="${IMGSZ:-384}"
INPUT_NAME="${INPUT_NAME:-input}"
MODEL_TAG="${MODEL_TAG:-litter_detector}"
CALIB_DIR="${CALIB_DIR:-/Volumes/T7/hobbies/litter-edge-ml/exports/int8_calib_v6_600}"
OUT_DIR="${OUT_DIR:-/Volumes/T7/hobbies/litter-edge-ml/exports}"

echo "[1/2] Building FP16 TensorRT engine (${MODEL_TAG}, ${INPUT_NAME}:1x3x${IMGSZ}x${IMGSZ})..."
trtexec \
  --onnx="$ONNX_PATH" \
  --saveEngine="$OUT_DIR/${MODEL_TAG}_fp16_${IMGSZ}.engine" \
  --fp16 \
  --shapes="${INPUT_NAME}:1x3x${IMGSZ}x${IMGSZ}" \
  --memPoolSize=workspace:2048MiB

echo "[2/2] Building INT8 TensorRT engine (with FP16 fallback)..."
# Note: Generate/supply an INT8 calibration cache via TensorRT IInt8EntropyCalibrator2
# pointing to the JPEG calibration images in: $CALIB_DIR
trtexec \
  --onnx="$ONNX_PATH" \
  --saveEngine="$OUT_DIR/${MODEL_TAG}_int8_${IMGSZ}.engine" \
  --int8 \
  --fp16 \
  --calib="$OUT_DIR/int8_calib_${IMGSZ}.cache" \
  --shapes="${INPUT_NAME}:1x3x${IMGSZ}x${IMGSZ}" \
  --memPoolSize=workspace:2048MiB
