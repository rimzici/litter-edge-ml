#!/usr/bin/env bash
export SSD_ROOT="/Volumes/T7/hobbies"
export PROJ_ROOT="$SSD_ROOT/litter-edge-ml"

export PIP_CACHE_DIR="$SSD_ROOT/.ml_cache/pip"
export TORCH_HOME="$SSD_ROOT/.ml_cache/torch"
export YOLO_CONFIG_DIR="$SSD_ROOT/.ml_cache/ultralytics"
export HF_HOME="$SSD_ROOT/.ml_cache/huggingface"
export RF_HOME="$SSD_ROOT/.ml_cache/roboflow"
export XDG_CACHE_HOME="$SSD_ROOT/.ml_cache/xdg"

source "$PROJ_ROOT/.venv/bin/activate"
cd "$PROJ_ROOT"
echo "Loaded litter-edge-ml environment on T7."
