#!/usr/bin/env bash
# End-to-end local colonoscopy report generation & evaluation pipeline (v2).
# Runs strictly against local vLLM (127.0.0.1); supports train/val/test splits.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_ROOT="${DATA_ROOT:-/root/workspace/data/medical_report}"
PROFILE="${PROFILE:-lingshu7b_local}"
API_CONFIG="${API_CONFIG:-$ROOT/configs/models/${PROFILE}.json}"
SPLIT_FILE="${SPLIT_FILE:-$ROOT/splits/split_v1.csv}"
SPLIT="${SPLIT:-test}"
WORKERS="${WORKERS:-4}"
RUN_NAME="${RUN_NAME:-${PROFILE}_${SPLIT}_$(date +%Y%m%d_%H%M%S)}"
OUT_DIR="${OUT_DIR:-$ROOT/runs/$RUN_NAME}"
if [ -z "${PYTHON:-}" ]; then
  if [ -x /root/workspace/envs/lingshu/bin/python ]; then
    PY=/root/workspace/envs/lingshu/bin/python
  else
    PY=python3
  fi
else
  PY="$PYTHON"
fi
EXTRA_INFER_ARGS="${EXTRA_INFER_ARGS:-}"

echo "============================================================"
echo "Pipeline Root : $ROOT"
echo "Data Root     : $DATA_ROOT"
echo "Model Config  : $API_CONFIG"
echo "Split         : $SPLIT ($SPLIT_FILE)"
echo "Run Out Dir   : $OUT_DIR"
echo "Workers       : $WORKERS"
echo "============================================================"

if [ ! -d "$DATA_ROOT" ]; then
  echo "ERROR: dataset directory not found: $DATA_ROOT"
  exit 1
fi

SPLIT_ARGS=()
if [ -n "$SPLIT_FILE" ] && [ -f "$SPLIT_FILE" ]; then
  SPLIT_ARGS=(--split-file "$SPLIT_FILE" --split "$SPLIT")
elif [ "$SPLIT" != "all" ]; then
  echo "ERROR: SPLIT=$SPLIT requested, but SPLIT_FILE not found: $SPLIT_FILE"
  echo "Run: $PY code/make_splits.py --data-root \"$DATA_ROOT\" first."
  exit 1
fi

mkdir -p "$OUT_DIR"/{json_scaffold,inference/raw_responses,visual_reports,final_reports,evaluation,logs}

echo "[1/7] Local vLLM connectivity test (synthetic image only)"
"$PY" "$ROOT/code/test_api.py" --api-config "$API_CONFIG"

echo "[2/7] Build JSON scaffolds for split=$SPLIT"
"$PY" "$ROOT/code/build_json.py" \
  --data-root "$DATA_ROOT" \
  --out "$OUT_DIR" \
  "${SPLIT_ARGS[@]}"

echo "[3/7] Run vision-language inference (split=$SPLIT, workers=$WORKERS)"
# shellcheck disable=SC2086
"$PY" "$ROOT/code/run_inference.py" \
  --data-root "$DATA_ROOT" \
  --api-config "$API_CONFIG" \
  --out "$OUT_DIR" \
  --workers "$WORKERS" \
  --skip-existing \
  "${SPLIT_ARGS[@]}" \
  $EXTRA_INFER_ARGS

echo "[4/7] Summarize latency & token usage"
"$PY" "$ROOT/code/summarize_inference.py" \
  --out "$OUT_DIR" \
  "${SPLIT_ARGS[@]}"

echo "[5/7] Merge nonvisual scaffolds + generated visual reports"
"$PY" "$ROOT/code/merge_reports.py" \
  --out "$OUT_DIR" \
  --strict \
  "${SPLIT_ARGS[@]}"

echo "[6/7] Validate JSON outputs against Draft 2020-12 schemas"
"$PY" "$ROOT/code/validate_json.py" \
  --root "$OUT_DIR" \
  --target all \
  --update \
  "${SPLIT_ARGS[@]}"

echo "[7/7] Evaluate lesion P/R/F1 (with bootstrap 95% CI) & ROUGE-L"
"$PY" "$ROOT/code/evaluate.py" \
  --data-root "$DATA_ROOT" \
  --out "$OUT_DIR" \
  "${SPLIT_ARGS[@]}"

echo "Done! Summary metrics written to: $OUT_DIR/evaluation/metrics_summary.json"
