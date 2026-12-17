#!/usr/bin/env bash
# Build SFT data (strictly train/val) and run LoRA / QLoRA fine-tuning via LLaMA-Factory or ms-swift.
set -euo pipefail

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
WORKSPACE="${WORKSPACE:-/root/workspace}"
CACHE_ROOT="${CACHE_ROOT:-$WORKSPACE/.cache}"
mkdir -p "$CACHE_ROOT"/{tmp,hf,vllm,inductor,triton}
export TMPDIR="$CACHE_ROOT/tmp"
export HF_HOME="$CACHE_ROOT/hf"
export TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/inductor"
export TRITON_CACHE_DIR="$CACHE_ROOT/triton"

PY_BIN="${PYTHON:-$WORKSPACE/envs/lingshu/bin/python}"
[ -x "$PY_BIN" ] || PY_BIN="python3"
LF_BIN="${LF_BIN:-$WORKSPACE/envs/lingshu/bin/llamafactory-cli}"
[ -x "$LF_BIN" ] || LF_BIN="llamafactory-cli"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-/root/workspace/data/medical_report}"
SPLIT_FILE="${SPLIT_FILE:-$ROOT/splits/split_v1.csv}"
CONFIG="${1:-$ROOT/configs/lora/lingshu7b_lora.yaml}"

if [ ! -f "$SPLIT_FILE" ]; then
  echo "ERROR: split file missing ($SPLIT_FILE). Freeze split_v1.csv before SFT!"
  exit 1
fi

echo "[1/2] Building multimodal SFT datasets (verifying zero test leakage)..."
"$PY_BIN" "$ROOT/code/build_sft_data.py" \
  --data-root "$DATA_ROOT" \
  --split-file "$SPLIT_FILE" \
  --out-dir "$ROOT/sft_data"

echo "[2/2] Launching LoRA fine-tuning with config: $CONFIG"
"$LF_BIN" train "$CONFIG"
