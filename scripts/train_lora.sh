#!/usr/bin/env bash
# Build SFT data (strictly train/val) and run LoRA / QLoRA fine-tuning via ms-swift 4.6+
# (supports both Qwen2.5-VL [Lingshu-7B/32B] and Qwen3.5/Qwen3.8 [Qwen3.8-27B] under transformers 5.24+).
#
# Usage:
#   CUDA_VISIBLE_DEVICES=4 MODEL=lingshu-7b  QUANT=none bash scripts/train_lora.sh
#   CUDA_VISIBLE_DEVICES=4 MODEL=qwen3.8-27b QUANT=bnb4 bash scripts/train_lora.sh
#   CUDA_VISIBLE_DEVICES=4 MODEL=lingshu-32b QUANT=bnb4 bash scripts/train_lora.sh
set -euo pipefail

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORKSPACE="${WORKSPACE:-/root/workspace}"
CACHE_ROOT="${CACHE_ROOT:-$WORKSPACE/.cache}"
mkdir -p "$CACHE_ROOT"/{tmp,hf,vllm,inductor,triton}
export TMPDIR="$CACHE_ROOT/tmp"
export HF_HOME="$CACHE_ROOT/hf"
export TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/inductor"
export TRITON_CACHE_DIR="$CACHE_ROOT/triton"
export MAX_PIXELS="${MAX_PIXELS:-589824}"

PY_BIN="${PYTHON:-$WORKSPACE/envs/lingshu/bin/python}"
[ -x "$PY_BIN" ] || PY_BIN="python3"
SWIFT_BIN="${SWIFT_BIN:-$WORKSPACE/envs/lingshu/bin/swift}"
[ -x "$SWIFT_BIN" ] || SWIFT_BIN="swift"

DATA_ROOT="${DATA_ROOT:-$WORKSPACE/data/medical_report}"
SPLIT_FILE="${SPLIT_FILE:-$ROOT/splits/split_v1.csv}"
FROZEN_SHA="1637a14efe713ca837e8507000b7815b744269fb413928cd407d46909b0597f2"

MODEL="${MODEL:-lingshu-7b}"
QUANT="${QUANT:-none}"        # none (bf16 LoRA) | bnb4 (4-bit QLoRA)
EPOCHS="${EPOCHS:-4}"
LR="${LR:-1e-4}"
LORA_RANK="${LORA_RANK:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"

case "$MODEL" in
  lingshu-7b)
    MODEL_DIR="${MODEL_DIR:-$WORKSPACE/models/Lingshu-7B}"
    OUT_DIR="${OUT_DIR:-$ROOT/runs/lora_lingshu7b}"
    ;;
  lingshu-32b)
    MODEL_DIR="${MODEL_DIR:-$WORKSPACE/models/Lingshu-32B}"
    OUT_DIR="${OUT_DIR:-$ROOT/runs/qlora_lingshu32b}"
    [ "$QUANT" = "none" ] && QUANT="bnb4"
    ;;
  qwen3.8-27b)
    MODEL_DIR="${MODEL_DIR:-$WORKSPACE/models/Qwen3.8-27B}"
    OUT_DIR="${OUT_DIR:-$ROOT/runs/qlora_qwen38_27b}"
    [ "$QUANT" = "none" ] && QUANT="bnb4"
    ;;
  *)
    echo "Unknown MODEL=$MODEL (expected lingshu-7b | lingshu-32b | qwen3.8-27b)"
    exit 1
    ;;
esac

if [ ! -f "$SPLIT_FILE" ]; then
  echo "ERROR: split file missing ($SPLIT_FILE)."
  exit 1
fi

ACTUAL_SHA="$(sha256sum "$SPLIT_FILE" | awk '{print $1}')"
if [ "$ACTUAL_SHA" != "$FROZEN_SHA" ]; then
  echo "ERROR: split_v1.csv SHA-256 ($ACTUAL_SHA) does not match frozen Gate G1 hash ($FROZEN_SHA)!"
  exit 1
fi

echo "[1/2] Building multimodal SFT datasets (verifying zero test leakage against frozen split_v1)..."
"$PY_BIN" "$ROOT/code/build_sft_data.py" \
  --data-root "$DATA_ROOT" \
  --split-file "$SPLIT_FILE" \
  --out-dir "$ROOT/sft_data"

QUANT_ARGS=()
if [ "$QUANT" = "bnb4" ]; then
  QUANT_ARGS=(--quant_bits 4 --quant_method bnb --bnb_4bit_compute_dtype bfloat16 --bnb_4bit_quant_type nf4)
fi

echo "[2/2] Launching ms-swift SFT for $MODEL (QUANT=$QUANT, OUT_DIR=$OUT_DIR)..."
"$SWIFT_BIN" sft \
  --model "$MODEL_DIR" \
  --dataset "$ROOT/sft_data/swift_train.jsonl" \
  --val_dataset "$ROOT/sft_data/swift_val.jsonl" \
  --train_type lora \
  --torch_dtype bfloat16 \
  --lora_rank "$LORA_RANK" \
  --lora_alpha "$LORA_ALPHA" \
  --lora_dropout 0.05 \
  --target_modules all-linear \
  --freeze_vit true \
  --freeze_aligner false \
  --num_train_epochs "$EPOCHS" \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --learning_rate "$LR" \
  --lr_scheduler_type cosine \
  --warmup_ratio 0.1 \
  --max_length 16384 \
  --gradient_checkpointing true \
  --eval_strategy epoch \
  --save_strategy epoch \
  --save_total_limit 2 \
  --logging_steps 5 \
  --output_dir "$OUT_DIR" \
  "${QUANT_ARGS[@]}"
