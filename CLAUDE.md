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
3. **Source Data Read-Only & Disk Layout**:
   - `/` (overlay, including `/root` and `/root/miniconda3`) only has **~13 GB free**, whereas `/root/workspace` has **1.4 TB free**!
   - **NEVER** create conda environments or caches under `/root` or `/root/miniconda3/envs`. Always use `bash scripts/setup_env_p2.sh` which puts the conda env at `/root/workspace/envs/lingshu` and all `CONDA_PKGS_DIRS`, `PIP_CACHE_DIR`, `TMPDIR`, `HF_HOME`, `VLLM_CACHE_ROOT`, `TORCHINDUCTOR_CACHE_DIR`, and `TRITON_CACHE_DIR` under `/root/workspace/.cache/`.
   - Raw server archive `/root/workspace/202609.zip` is converted in ~5s (skipping `.mp4` videos, excluding the 91 portrait report screenshots to prevent PII/diagnosis leakage, and whitelist-scrubbing all PII) into `/root/workspace/data/medical_report` via `python3 code/prepare_202609_dataset.py`.
4. **Domestic Network Only**:
   - The server cannot access Google or `huggingface.co` directly.
   - Use domestic mirrors for Python packages (`pip install -i https://pypi.tuna.tsinghua.edu.cn/simple ...`).
   - Model weights (~130 GB) are available on **domestic ModelScope (`modelscope.cn`)**! Test `modelscope.cn` connectivity in P0; if reachable, download directly on the server via `python3 scripts/download_modelscope.py --out-dir /root/workspace/models` (pure stdlib, HTTP Range resume + SHA-256 verification). Otherwise receive via SFTP into `/root/workspace/models/`.
5. **Hardware Envelope**:
   - GPUs: `GPU 0..3` = `4× RTX 4090 (24 GB)`, **`GPU 4`** = **`1× RTX 6000D (85,651 MiB)`**.
   - **Immediate window**: `GPU 4` (RTX 6000D) has ~62 GiB free and user cap is **60 GB** → always pass `CUDA_VISIBLE_DEVICES=4` and `MEM_UTIL=0.65` (allocates ≤ 55.6 GiB out of 85.6 GiB total). Use `MODE=bf16` for `Lingshu-7B` and `MODE=fp8` for `Qwen3.8-27B` / `Lingshu-32B` while under the 60 GB cap.
   - **~3–4 hours later**: Full **80+ GB** on `GPU 4` (`MEM_UTIL=0.88`) and all **4× RTX 4090** (`GPU 0,1,2,3`) become available.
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

### Phase P1.5 + P2 + P3 — Dataset Conversion, Environment, vLLM Smoke Test & Split Proposal
1. **Convert `202609.zip` (PII-scrubbed, skip MP4s, drop 91 portrait report screenshots)**:
   ```bash
   python3 code/prepare_202609_dataset.py --zip-path /root/workspace/202609.zip --out-dir /root/workspace/data/medical_report
   python3 code/build_json.py --data-root /root/workspace/data/medical_report --out /root/workspace/runs/scaffold_check --expected-n 91
   python3 code/validate_json.py --root /root/workspace/runs/scaffold_check --target scaffold
   ```
   Verify `n_cases == 91`, `n_landscape_keyframes_kept == 754`, `n_portrait_screenshots_excluded == 91`, and `n_invalid == 0`. Inspect `unmapped_non_normal_clauses` in `/root/workspace/data/medical_report/conversion_audit.json` to ensure no lesion diagnosis phrase was missed.
2. **Propose Stratified Split (`P3`)**:
   ```bash
   python3 code/make_splits.py --data-root /root/workspace/data/medical_report --train-ratio 0.60 --val-ratio 0.15 --test-ratio 0.25 --seed 20261217
   ```
   Stage `splits/split_v1.meta.json` (NEVER `splits/split_v1.csv`).
3. **Create Isolated Env on `/root/workspace` (`P2`)**:
   ```bash
   bash scripts/setup_env_p2.sh
   ```
   Confirm `/` overlay free space did NOT shrink! Also verify whether the installed `vllm` and `transformers` support `Qwen3.8-27B`'s `config.json` architecture (once `Qwen3.8-27B/config.json` is downloaded); if `llamafactory` lacks Qwen3.8 template support, install `ms-swift` into `/root/workspace/envs/lingshu` as well (`PIP_CACHE_DIR=/root/workspace/.cache/pip /root/workspace/envs/lingshu/bin/pip install -i https://pypi.tuna.tsinghua.edu.cn/simple ms-swift`).
4. **Offline vLLM Smoke Test on `GPU 4` (`CUDA_VISIBLE_DEVICES=4`)**:
   - As soon as `Lingshu-7B` finishes downloading in `/root/workspace/models/Lingshu-7B`, launch `CUDA_VISIBLE_DEVICES=4 MODEL=lingshu-7b MEM_UTIL=0.55 bash scripts/serve_vllm.sh`, test `test_api.py --api-config configs/models/lingshu7b_local.json`, and run a 1-case dry test or 12-synthetic-image request to measure VRAM and latency, then stop vLLM cleanly. (Test `Qwen3.8-27B` and `Lingshu-32B` once their downloads complete).
5. Write aggregate results (including `conversion_audit.json` summary, `split_v1.meta.json` counts, download progress, and `Lingshu-7B` vLLM serving test) into `handoff/02_data_env_split.md`, run `python3 scripts/check_public_repo_safety.py`, commit `handoff/02_data_env_split.md` + `splits/split_v1.meta.json`, and push!
6. **GATE G1**: Wait for User/Local Agent approval of `split_v1.meta.json` and `conversion_audit.json` before running `SPLIT=test` inference (`P4`).

### Frozen Split Hash (Gate G1 Approved)
- `splits/split_v1.csv` SHA-256: **`1637a14efe713ca837e8507000b7815b744269fb413928cd407d46909b0597f2`** (`train=54`, `val=14`, `test=23`, `seed=20261217`).
- Never regenerate or modify `splits/split_v1.csv`. Verify `sha256sum splits/split_v1.csv` before P4 and P5.

### Phase P4 — Zero-Shot Direct Comparison
1. Check `nvidia-smi` first:
   - Use **native `bf16`** for `Qwen3.8-27B` and `Lingshu-32B` if `GPU 4` now has ≥ 78 GiB free (`MODE=bf16 MEM_UTIL=0.90`) OR all `4× RTX 4090` have ≥ 21 GiB free (`MODE=bf16 TP=4 CUDA_VISIBLE_DEVICES=0,1,2,3 MEM_UTIL=0.88`).
   - Otherwise use `MODE=fp8 MEM_UTIL=0.65 CUDA_VISIBLE_DEVICES=4` for **both** `Qwen3.8-27B` and `Lingshu-32B` (keep both large models at identical precision for fairness; `Lingshu-7B` always uses `MODE=bf16`).
2. Sanity check / decoding check on `SPLIT=val` (14 cases) first: verify JSON legality rate and Chinese output; only test `--guided-json` on `val` if JSON legality < 100%. Lock **one** config per model before touching `test`.
3. Evaluate **once** on `SPLIT=test` (23 cases) for each model (`WORKERS=2` or `4`):
   - **E1**: `DATA_ROOT=/root/workspace/data/medical_report PROFILE=qwen38_27b_local SPLIT=test RUN_NAME=E1_qwen38_27b_zeroshot_test bash run_all.sh`
   - **E2**: `DATA_ROOT=/root/workspace/data/medical_report PROFILE=lingshu7b_local SPLIT=test RUN_NAME=E2_lingshu7b_zeroshot_test bash run_all.sh`
   - **E3**: `DATA_ROOT=/root/workspace/data/medical_report PROFILE=lingshu32b_local SPLIT=test RUN_NAME=E3_lingshu32b_zeroshot_test bash run_all.sh`
4. Summarize `val` tuning + `test` `metrics_summary.json` (including 95% bootstrap CIs) and `inference_summary.json` into `handoff/04_zeroshot.md` (no per-case rows!), pass `check_public_repo_safety.py`, commit & push!

### Phase P5 — LoRA / QLoRA Fine-Tuning (via `ms-swift 4.6+`)
1. **P5a Pilot**: Train `Lingshu-7B` LoRA (`CUDA_VISIBLE_DEVICES=4 MODEL=lingshu-7b QUANT=none bash scripts/train_lora.sh`), serve best val checkpoint via vLLM (`LORA_PATH=...`) or `swift export --merge_lora true` into `/root/workspace/models/merged_lora_lingshu7b` and serve with vLLM, verify on `SPLIT=val`, then evaluate **once** on `SPLIT=test` (`E4`). Write `handoff/05a_pilot.md` and push.
2. **P5b Main Comparison**: Run 4-bit QLoRA on `GPU 4` for `Qwen3.8-27B` (`MODEL=qwen3.8-27b QUANT=bnb4 bash scripts/train_lora.sh`, `E5`) and `Lingshu-32B` (`MODEL=lingshu-32b QUANT=bnb4 bash scripts/train_lora.sh`, `E6`), select best checkpoint strictly on `val`, merge/serve via vLLM, and evaluate each **once** on `SPLIT=test`. Write `handoff/05b_lora.md` and push.
