#!/usr/bin/env bash
# Phase P2: Create isolated conda environment & caches ENTIRELY under /root/workspace
# so the 13 GB `/` overlay filesystem never fills up!
set -euo pipefail

WORKSPACE="${WORKSPACE:-/root/workspace}"
ENV_PREFIX="${ENV_PREFIX:-$WORKSPACE/envs/lingshu}"
CACHE_ROOT="${CACHE_ROOT:-$WORKSPACE/.cache}"
PYPI_MIRROR="${PYPI_MIRROR:-https://pypi.tuna.tsinghua.edu.cn/simple}"

mkdir -p "$WORKSPACE/envs" \
         "$CACHE_ROOT"/{conda_pkgs,pip,tmp,hf,vllm,inductor,triton}

export CONDA_PKGS_DIRS="$CACHE_ROOT/conda_pkgs"
export PIP_CACHE_DIR="$CACHE_ROOT/pip"
export TMPDIR="$CACHE_ROOT/tmp"
export HF_HOME="$CACHE_ROOT/hf"
export VLLM_CACHE_ROOT="$CACHE_ROOT/vllm"
export TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/inductor"
export TRITON_CACHE_DIR="$CACHE_ROOT/triton"

echo "[1/3] Checking disk headroom..."
df -h / "$WORKSPACE"

if [ ! -x "$ENV_PREFIX/bin/python" ]; then
  echo "[2/3] Creating conda env at $ENV_PREFIX (Python 3.11)..."
  conda create --prefix "$ENV_PREFIX" python=3.11 -y
else
  echo "[2/3] Conda env already exists at $ENV_PREFIX"
fi

echo "[3/3] Installing latest vLLM, jsonschema, Pillow, requests, bitsandbytes, and LLaMA-Factory via $PYPI_MIRROR..."
"$ENV_PREFIX/bin/pip" install -i "$PYPI_MIRROR" --upgrade pip
"$ENV_PREFIX/bin/pip" install -i "$PYPI_MIRROR" \
  vllm \
  accelerate \
  peft \
  bitsandbytes \
  qwen-vl-utils \
  jsonschema \
  Pillow \
  requests \
  llamafactory

echo "Environment verification:"
"$ENV_PREFIX/bin/python" -c "import torch, transformers, vllm, jsonschema; print('torch=', torch.__version__, 'cuda=', torch.cuda.is_available(), 'transformers=', transformers.__version__, 'vllm=', vllm.__version__)"
df -h / "$WORKSPACE"
