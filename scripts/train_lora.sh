#!/usr/bin/env bash
# Build SFT data (strictly train/val) and run LoRA / QLoRA fine-tuning via LLaMA-Factory or ms-swift.
set -euo pipefail

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-/root/workspace/data/medical_report}"
SPLIT_FILE="${SPLIT_FILE:-$ROOT/splits/split_v1.csv}"
CONFIG="${1:-$ROOT/configs/lora/lingshu7b_lora.yaml}"

if [ ! -f "$SPLIT_FILE" ]; then
  echo "ERROR: split file missing ($SPLIT_FILE). Freeze split_v1.csv before SFT!"
  exit 1
fi

echo "[1/2] Building multimodal SFT datasets (verifying zero test leakage)..."
python3 "$ROOT/code/build_sft_data.py" \
  --data-root "$DATA_ROOT" \
  --split-file "$SPLIT_FILE" \
  --out-dir "$ROOT/sft_data"

echo "[2/2] Launching LoRA fine-tuning with config: $CONFIG"
llamafactory-cli train "$CONFIG"
