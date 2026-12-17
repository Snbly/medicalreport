#!/usr/bin/env bash
# Launch offline local vLLM OpenAI-compatible server bound strictly to 127.0.0.1.
# Usage examples:
#   MODEL=lingshu-7b  CUDA_VISIBLE_DEVICES=0 bash scripts/serve_vllm.sh
#   MODEL=lingshu-32b MODE=fp8 CUDA_VISIBLE_DEVICES=0 MEM_UTIL=0.70 bash scripts/serve_vllm.sh
#   MODEL=lingshu-32b MODE=bf16 TP=4 CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/serve_vllm.sh
#   MODEL=qwen3.8-27b MODE=fp8 CUDA_VISIBLE_DEVICES=0 MEM_UTIL=0.70 bash scripts/serve_vllm.sh
#   MODEL=lingshu-7b  LORA_PATH=/path/to/lora_ckpt bash scripts/serve_vllm.sh
set -euo pipefail

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

WORKSPACE="${WORKSPACE:-/root/workspace}"
CACHE_ROOT="${CACHE_ROOT:-$WORKSPACE/.cache}"
mkdir -p "$CACHE_ROOT"/{tmp,hf,vllm,inductor,triton}
export TMPDIR="$CACHE_ROOT/tmp"
export HF_HOME="$CACHE_ROOT/hf"
export VLLM_CACHE_ROOT="$CACHE_ROOT/vllm"
export TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/inductor"
export TRITON_CACHE_DIR="$CACHE_ROOT/triton"

VLLM_BIN="${VLLM_BIN:-}"
if [ -z "$VLLM_BIN" ]; then
  if [ -x "$WORKSPACE/envs/lingshu/bin/vllm" ]; then
    VLLM_BIN="$WORKSPACE/envs/lingshu/bin/vllm"
  else
    VLLM_BIN="vllm"
  fi
fi

MODELS_ROOT="${MODELS_ROOT:-$WORKSPACE/models}"
MODEL="${MODEL:-lingshu-7b}"
MODE="${MODE:-bf16}"          # bf16 | fp8
TP="${TP:-1}"
MEM_UTIL="${MEM_UTIL:-0.65}"
MAX_LEN="${MAX_LEN:-32768}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"
MAX_IMAGES="${MAX_IMAGES:-12}"
MAX_PIXELS="${MAX_PIXELS:-802816}"
LORA_PATH="${LORA_PATH:-}"

case "$MODEL" in
  lingshu-7b)
    MODEL_DIR="${MODEL_DIR:-$MODELS_ROOT/Lingshu-7B}"
    PORT="${PORT:-8000}"
    ;;
  lingshu-32b)
    MODEL_DIR="${MODEL_DIR:-$MODELS_ROOT/Lingshu-32B}"
    PORT="${PORT:-8001}"
    ;;
  qwen3.8-27b)
    MODEL_DIR="${MODEL_DIR:-$MODELS_ROOT/Qwen3.8-27B}"
    PORT="${PORT:-8002}"
    ;;
  *)
    echo "Unknown MODEL=$MODEL (expected lingshu-7b | lingshu-32b | qwen3.8-27b)"
    exit 1
    ;;
esac

if [ ! -d "$MODEL_DIR" ]; then
  echo "ERROR: local model weights directory not found: $MODEL_DIR"
  exit 1
fi

QUANT_ARGS=()
if [ "$MODE" = "fp8" ]; then
  QUANT_ARGS=(--quantization fp8)
fi

LORA_ARGS=()
if [ -n "$LORA_PATH" ]; then
  LORA_ARGS=(--enable-lora --max-lora-rank 32 --lora-modules "${MODEL}=${LORA_PATH}")
fi

echo "Starting offline vLLM ($VLLM_BIN) for $MODEL from $MODEL_DIR on 127.0.0.1:$PORT (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}, TP=$TP, MODE=$MODE, MEM_UTIL=$MEM_UTIL)"
exec "$VLLM_BIN" serve "$MODEL_DIR" \
  --served-model-name "$MODEL" \
  --host 127.0.0.1 \
  --port "$PORT" \
  --tensor-parallel-size "$TP" \
  --max-model-len "$MAX_LEN" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --gpu-memory-utilization "$MEM_UTIL" \
  --limit-mm-per-prompt "{\"image\": ${MAX_IMAGES}}" \
  --mm-processor-kwargs "{\"max_pixels\": ${MAX_PIXELS}}" \
  --trust-remote-code \
  "${QUANT_ARGS[@]}" \
  "${LORA_ARGS[@]}"
