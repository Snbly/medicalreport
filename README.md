# Colonoscopy Structured Report Pipeline (v2 — Local vLLM + Splits + LoRA)

End-to-end colonoscopy multimodal visual report generation, stratified splitting, LoRA SFT preparation, schema validation, and bootstrap evaluation pipeline comparing **Lingshu-7B / Lingshu-32B** and **Qwen3.8-27B** completely offline on local GPUs.

> **Data & Security Notice**: This repository contains **zero** patient data, clinical reports, images, model weights, or API keys. All inference runs strictly against local loopback (`127.0.0.1`) vLLM endpoints (`HF_HUB_OFFLINE=1`).

## Key Capabilities (v2)

- **100% Local Offline Execution**: Model profiles in `configs/models/` target local vLLM OpenAI-compatible servers (`lingshu7b_local`, `lingshu32b_local`, `qwen38_27b_local`). Non-loopback endpoints are refused by default.
- **Group-Aware Multi-Label Stratified Splits**: `code/make_splits.py` performs iterative stratification across 7 lesion labels + normal cases into `train / val / test` (default `60% / 15% / 25%`) plus 5-fold CV indices, keeping multiple exams from the same patient in the same split.
- **Split-Scoped Pipeline & Concurrent Inference**: `build_json.py`, `run_inference.py`, `merge_reports.py`, `validate_json.py`, and `evaluate.py` all support `--split-file` and `--split`, isolated `--out runs/<RUN_NAME>` directories, `--workers N` concurrency, `--skip-existing` resumability, and transient error retries.
- **Bootstrap 95% Confidence Intervals**: `code/evaluate.py` computes 1,000-iteration bootstrap 95% CIs on Macro-F1, Micro-F1, per-class F1, and character-level ROUGE-L.
- **Zero-Leakage Multimodal SFT Builder**: `code/build_sft_data.py` generates schema-validated LLaMA-Factory ShareGPT and ms-swift multimodal SFT files strictly from `train` and `val`, cryptographically asserting zero overlap with `test`.
- **Public Repo Guard**: `scripts/check_public_repo_safety.py` blocks accidental commits of keys, weights, archives, images, split CSVs, or clinical text.

## Quick Start (Server)

```bash
# 0. Inspect dataset archive without modifying it
python3 code/inspect_dataset.py --path /root/workspace/202609.zip

# 1. Generate stratified train/val/test split (freeze after review)
python3 code/make_splits.py --data-root "$DATA_ROOT"

# 2. Start local offline vLLM server (in tmux pane 1)
MODEL=lingshu-7b CUDA_VISIBLE_DEVICES=0 bash scripts/serve_vllm.sh

# 3. Run full pipeline on test split (in tmux pane 2)
DATA_ROOT="$DATA_ROOT" PROFILE=lingshu7b_local SPLIT=test RUN_NAME=E2_lingshu7b_test bash run_all.sh

# 4. Run synthetic end-to-end smoke test anytime (requires no GPU or real data)
python3 tests/smoke_test.py

# 5. Before committing handoff summaries to GitHub
python3 scripts/check_public_repo_safety.py
```

See [CLAUDE.md](CLAUDE.md) for the full Server Agent collaboration protocol and phase gates.
