# CLAUDE.md — Server Agent Operating Manual

You are the **Server Execution Agent (Claude Code)** collaborating with the **Local Agent** and the **User** through this GitHub repository (`https://github.com/Snbly/medicalreport`).

## 1. Hard Rules (Read Before Every Command)

1. **Public Repository Safety**: `Snbly/medicalreport` is a **PUBLIC** GitHub repository.
   - **NEVER** commit patient images, clinical report text, `cases.csv`, `splits/*.csv` (case IDs), `runs/`, per-case predictions, model weights, or credentials/tokens.
   - **ONLY** commit aggregate handoff reports (`handoff/*.md`) and aggregate split metadata (`splits/*.meta.json`).
   - **ALWAYS** run `python3 scripts/check_public_repo_safety.py` before every `git commit` and `git push`.
2. **Strict Local-Only Inference (Zero Data Egress)**:
   - Patient keyframes and reports must **NEVER** be sent to any external API.
   - All models (`Lingshu-7B`, `Lingshu-32B`, `Qwen3.8-27B`) run locally via vLLM bound strictly to `127.0.0.1` with `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`.
3. **Source Data Read-Only**:
   - Primary server archive: `/root/workspace/202609.zip` (extract to `/root/workspace/data/` without modifying the original `.zip`).
4. **Domestic Network Only**:
   - The server cannot access Google or `huggingface.co` directly.
   - Use domestic mirrors for Python packages (`pip install -i https://pypi.tuna.tsinghua.edu.cn/simple ...`).
   - Model weights (~130 GB) are available on **domestic ModelScope (`modelscope.cn`)**! Test `modelscope.cn` connectivity in P0; if reachable, download directly on the server via `python3 scripts/download_modelscope.py --out-dir /root/workspace/models` (pure stdlib, HTTP Range resume + SHA-256 verification). Otherwise receive via SFTP into `/root/workspace/models/`.
5. **Hardware Envelope (Isolated Container)**:
   - GPUs: `1× RTX PRO 6000D (84 GB)` + `4× RTX 4090 (24 GB)`.
   - **Immediate window**: RTX PRO 6000D cap is **60 GB** (set `MEM_UTIL=0.68` on 84 GB card so total allocation stays ≤ 60 GB; use `MODE=fp8` for 27B/32B if running inside 60 GB).
   - **~3–4 hours later**: Full **80+ GB** on RTX PRO 6000D and all **4× RTX 4090** available (`bf16` on 6000D or `TP=4` across 4×4090).
6. **Code Ownership**:
   - Do not silently alter core pipeline scoring/splitting logic in `code/`. If you hit a bug or dataset schema mismatch in `202609.zip`, document the exact error and anonymized file layout in `handoff/` so Local Agent can patch and push cleanly.

---

## 2. Phase Workflow & Handoff Protocol

Write a concise report `handoff/<phase>.md` at the end of each phase, run `python3 scripts/check_public_repo_safety.py`, then `git add handoff/<phase>.md && git commit && git push`.

### Phase P0 — Server & Dataset Reconnaissance (Run First)
Inspect the container and `/root/workspace/202609.zip` (do not start training yet) and write `handoff/00_recon.md`:
1. `nvidia-smi` summary (visible GPUs, VRAM capacity/free, driver & CUDA version).
2. Disk free space (`df -h /root /root/workspace` — confirm ≥ 250 GB free for `/root/workspace/models` + extracted data + checkpoints).
3. Conda environments & installed Python / PyTorch / vLLM / transformers / LLaMA-Factory / ms-swift versions.
4. Network check: verify `git pull`/`git push` to `github.com/Snbly/medicalreport` and `pypi.tuna.tsinghua.edu.cn`.
5. **Dataset inspection of `/root/workspace/202609.zip`** (and check if `/root/workspace/medVQA/data/VQA/medical_report` also exists):
   - Run `python3 code/inspect_dataset.py --path /root/workspace/202609.zip`.
   - Check internal directory tree depth and file types (`unzip -l /root/workspace/202609.zip` — **redact** any filenames if they contain real patient names!).
   - Report whether `202609.zip` already follows `cases/*.txt` + `frames/*.jpg` + `labels/cases.csv` + `labels/frame_index.csv`, OR if it is a raw export requiring a preprocessing adapter.
   - If `cases.csv` exists: report total case count, total frame count, image resolution summary, `cases.csv` column names, positive counts for the 7 lesion labels (`polyps, hemorrhoid, diverticulosis, erosion, scar, ulcer, colitis`), no-lesion count, and whether multiple exams per patient exist.

> **GATE G0**: Push `handoff/00_recon.md` and pause if `202609.zip` needs a format adapter. If `202609.zip` is already pipeline-ready, proceed directly to P2 environment setup while weights finish uploading.

### Phase P2 — Environment & Offline vLLM Smoke Test
1. Create/use dedicated conda env (`conda create -n lingshu python=3.11 -y`) using Tsinghua mirror; install `vllm`, `jsonschema`, `Pillow`, `requests`, and `llamafactory` (or `ms-swift` if needed for `Qwen3.8-27B`).
2. Verify uploaded weights in `/root/workspace/models/{Lingshu-7B,Qwen3.8-27B,Lingshu-32B}` against `SHA256SUMS`.
3. Launch each model via `bash scripts/serve_vllm.sh`, test with `python3 code/test_api.py --api-config configs/models/<profile>.json`, and test a 12-image dummy request to record peak VRAM and latency. Kill vLLM server cleanly before starting the next model.
4. Write `handoff/02_serving.md`.

### Phase P3 — Multi-Label Stratified Split (`train / val / test`)
1. Run:
   ```bash
   python3 code/make_splits.py --data-root "$DATA_ROOT" --train-ratio 0.60 --val-ratio 0.15 --test-ratio 0.25 --seed 20261217
   ```
2. Commit `splits/split_v1.meta.json` (NEVER `split_v1.csv`!) and `handoff/03_split.md`.
3. **GATE G1**: Wait for User/Local Agent confirmation to freeze `split_v1.csv` (record its SHA-256). Once frozen, never modify it and never tune hyperparameters on `test`.

### Phase P4 — Zero-Shot Direct Comparison
1. Optional sanity check / decoding parameter check on `SPLIT=val` (`presence_penalty`, `max_tokens`, `--guided-json`). Pick **one** config per model.
2. Evaluate **once** on `SPLIT=test` for each model:
   - **E1**: `PROFILE=qwen38_27b_local SPLIT=test RUN_NAME=E1_qwen38_27b_zeroshot_test bash run_all.sh`
   - **E2**: `PROFILE=lingshu7b_local SPLIT=test RUN_NAME=E2_lingshu7b_zeroshot_test bash run_all.sh`
   - **E3**: `PROFILE=lingshu32b_local SPLIT=test RUN_NAME=E3_lingshu32b_zeroshot_test bash run_all.sh`
3. Summarize aggregate `metrics_summary.json` and `inference_summary.json` into `handoff/04_zeroshot.md` (no per-case rows!).

### Phase P5 — LoRA / QLoRA Fine-Tuning
1. **P5a Pilot**: Train `Lingshu-7B` LoRA (`bash scripts/train_lora.sh configs/lora/lingshu7b_lora.yaml`), serve best val checkpoint with `LORA_PATH=... bash scripts/serve_vllm.sh`, verify on `SPLIT=val` (and record `E4` on `SPLIT=test`). Write `handoff/05a_pilot.md`.
2. **P5b Main Comparison**: Run 4-bit QLoRA on RTX PRO 6000D for `Qwen3.8-27B` (`configs/lora/qwen38_27b_qlora.yaml`, `E5`) and `Lingshu-32B` (`configs/lora/lingshu32b_qlora.yaml`, `E6`), select best checkpoint strictly on `val`, and evaluate each once on `SPLIT=test`. Write `handoff/05b_lora.md`.
