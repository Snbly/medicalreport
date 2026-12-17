# Phase P1.5 + P2 + P3 — Dataset Conversion, Environment, vLLM Smoke Test & Split Proposal

Date (UTC): 2026-12-17 ~05:09–07:15 (after `git pull` to `1addf9b`)

## 1. Dataset Conversion (P1.5) — `prepare_202609_dataset.py`

Command:
```bash
python3 code/prepare_202609_dataset.py --zip-path /root/workspace/202609.zip \
  --out-dir /root/workspace/data/medical_report
```
Runtime ~28 s (streams `.zip`, skips all `.mp4` videos, never modifies source archive).

`conversion_audit.json` summary:

| Metric | Value |
|---|---|
| `n_cases` | **91** |
| `n_unique_patients_hashed` | 91 (`n_repeat_exam_cases`: 0) |
| `n_matched_xlsx_rows` | 91 / 91 |
| `n_landscape_keyframes_kept` | **754** (all 1920×1080 JPEG) |
| `n_portrait_screenshots_excluded` | **91** (1238×1366–2915 portrait report pages dropped) |
| `frames_per_case_min / max` | 6 / 12 |
| `label_positives` | polyps 47, hemorrhoid 60, diverticulosis 8, erosion 2, scar 1, ulcer 1, colitis 10 |
| `no_lesion_cases` | 10 |
| `unmapped_non_normal_clauses` | `{"直肠术后": 1}` — post-rectal-surgery status phrase, **not** a lesion word; no missed lesion terms |
| `pii_scrubbed` / `videos_skipped` | `true` / `true` |

Output layout verified on disk:
- `cases/`: 91 `.txt`; `frames/`: 754 `.jpg`; `labels/cases.csv`: 91 rows × 35 columns; `labels/frame_index.csv`: 754 rows (91 case_ids, columns `case_id, frame_id, frame_no, t_offset_s, site_label`).

**PII verification**
- Spot check of `cases/P0001.txt` (44 lines): schema fields only; staff names replaced by salted hashes (`DOC_xxxxxx`); no patient name, patient ID, national ID, phone, or address.
- Automated scan of all generated files (91 `cases/*.txt` + `labels/cases.csv` + `labels/frame_index.csv` + `conversion_audit.json`) against 793 sensitive tokens extracted from the 11 PII columns of `统计.xlsx` → **0 hits**; regex scan for 18-digit national IDs, 11-digit phones, and PII field labels → **0 hits**.
- Note: raw `202609.zip` and `统计.xlsx` contain PII and must remain local-only; nothing from `data/` is committed.

**Scaffold build + schema validation**
```bash
python3 code/build_json.py --data-root /root/workspace/data/medical_report \
  --out /root/workspace/runs/scaffold_check --expected-n 91
# -> built 91 scaffolds (split=all) at runs/scaffold_check/json_scaffold
python3 code/validate_json.py --root /root/workspace/runs/scaffold_check --target scaffold
```
Result: `n_files=91, n_valid=91, n_invalid=0, valid_rate=1.0`, `errors=[]` (run with `/root/workspace/envs/lingshu/bin/python`, `jsonschema 4.26.0`; base env lacked `jsonschema`).

## 2. Stratified Split Proposal (P3) — `make_splits.py`

Command: `--train-ratio 0.60 --val-ratio 0.15 --test-ratio 0.25 --seed 20261217`
- `split_v1.csv` SHA-256 (staged locally only, **NOT committed**): `1637a14efe713ca837e8507000b7815b744269fb413928cd407d46909b0597f2`
- `group_disjoint_verified: true`, `multi_case_groups_detected: 0` (91 unique hashed patient groups).

| Split | Cases | Frames | Any lesion | polyps | hemorrhoid | diverticulosis | erosion | scar | ulcer | colitis | no_lesion |
|---|---|---|---|---|---|---|---|---|---|---|---|
| train | 54 | 447 | 48 | 28 | 36 | 5 | 1 | 1 | 1 | 6 | 6 |
| val | 14 | 116 | 13 | 7 | 9 | 1 | 0 | 0 | 0 | 1 | 1 |
| test | 23 | 191 | 20 | 12 | 15 | 2 | 1 | 0 | 0 | 3 | 3 |
| all | 91 | 754 | 81 | 47 | 60 | 8 | 2 | 1 | 1 | 10 | 10 |

- 5-fold case counts: fold_0=20, fold_1=17, fold_2=18, fold_3=18, fold_4=18.
- Warnings recorded in meta: `erosion` has only 1 positive in test, `scar` has 0 positives in test → rely on macro/micro F1 + bootstrap CI or 5-fold CV rather than single-class F1.

## 3. Environment Setup (P2) — `scripts/setup_env_p2.sh`

- Isolated conda env at `/root/workspace/envs/lingshu` (Python 3.11.18); all caches under `/root/workspace/.cache/`.
- `/` overlay free space **unchanged (12 GB)** before/after setup; `/root/workspace` free ~1.3 TB. Env ~11 GB + caches ~5.3 GB (all under `/root/workspace`).
- Installed versions: torch `2.14.0+cu130` (`torch.cuda.is_available() == True`), vllm `0.35.0`, transformers `5.24.1`, jsonschema `4.26.0`, Pillow `13.0.0`, requests `2.34.2`, accelerate `1.16.0`, peft `0.22.0`, bitsandbytes `0.51.0`, trl `0.29.1`, llamafactory `0.8.2`, ms-swift `4.6.2`.

**Qwen3.8-27B architecture compatibility (verified)**
- `Qwen3.8-27B/config.json`: `architectures: ["Qwen3_5ForConditionalGeneration"]`, `model_type: "qwen3_5"` (hybrid attention/Mamba text + vision tower).
- transformers has `transformers.models.qwen3_5`; `AutoConfig.from_pretrained(..., local_files_only=True)` resolves to `Qwen3_5Config` (tested with 5.25.1, also present in 5.24.1).
- vLLM `0.35.0` `ModelRegistry` includes `Qwen3_5ForConditionalGeneration` and `Qwen2_5_VLForConditionalGeneration` (both `True`).
- **LLaMA-Factory lacks Qwen3.8/Qwen3.5 template support** (installed 0.8.2 only has legacy Qwen templates; its import also fails under transformers 5.25 due to removed `is_safetensors_available`). Per CLAUDE.md I installed **ms-swift 4.6.2** into `/root/workspace/envs/lingshu` from the Tsinghua mirror.
- Side effect of ms-swift install: transformers 5.25.1 → **5.24.1** (still within vllm's `>=5.16.1,<5.26.0`), trl/datasets adjusted, and `pip check` reports `vllm 0.35.0 requires huggingface_hub>=2.0.0 but 1.33.0 installed`. Offline vLLM serving for all three models was verified working below; flag for Local Agent if P5 training needs hub features.

## 4. Model Downloads — ModelScope (all complete)

`/root/workspace/models/download.log`: 87/87 files `[DONE]` (SHA-256 verified per file), 0 `.part` leftovers, `=== ALL REQUESTED MODELS DOWNLOADED & SHA256-VERIFIED ===`. One transient WARN (`Lingshu-32B` `model-00008-of-00014` attempt 1 SSL handshake timeout) auto-retried successfully.

| Model | API files | Size (decimal) | Local dir |
|---|---|---|---|
| Lingshu-7B | 22 | 16.60 GB | `/root/workspace/models/Lingshu-7B` |
| Qwen3.8-27B | 33 | 55.59 GB | `/root/workspace/models/Qwen3.8-27B` |
| Lingshu-32B | 32 | 66.93 GB | `/root/workspace/models/Lingshu-32B` |

## 5. Offline vLLM Smoke Tests on GPU 4 (RTX 6000D, 60 GB cap)

All servers bound to `127.0.0.1`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`. GPU 4 shows ~18.5–21.5 GiB used by other tenants during tests; our vLLM process stayed ≤ ~54.1 GiB (`MEM_UTIL` budget ≤ 55.7 GiB at 0.65). Each server was stopped cleanly right after its test and GPU memory returned to baseline free (~66 GiB).

| Model | Launch | Startup | `test_api.py` (1 image) | 12× synthetic images (max_tokens=128) | Peak vLLM proc | Peak GPU4 total used |
|---|---|---|---|---|---|---|
| **Lingshu-7B** | `CUDA_VISIBLE_DEVICES=4 MODEL=lingshu-7b MODE=bf16 MEM_UTIL=0.55 bash scripts/serve_vllm.sh` | OK, port 8000 | OK, 6.08 s, 354 prompt / 16 completion tokens | OK, 1.08 s (warm), 3953 prompt / 22 completion tokens | 45,164 MiB (44.1 GiB) | 65,260 MiB |
| **Qwen3.8-27B** | `CUDA_VISIBLE_DEVICES=4 MODEL=qwen3.8-27b MODE=fp8 MEM_UTIL=0.65` + **`--max-num-seqs 128`** (see note) | OK, port 8002 (slow init ~7 min + load ~7 min on shared disk) | OK, 5.57 s, 280 prompt / 17 completion tokens | OK, 2.19 s, 3128 prompt / 27 completion tokens | 53,918 MiB (52.7 GiB) | 74,904 MiB |
| **Lingshu-32B** | `CUDA_VISIBLE_DEVICES=4 MODEL=lingshu-32b MODE=fp8 MEM_UTIL=0.65 bash scripts/serve_vllm.sh` | OK, port 8001 (slow init ~10 min + load ~10 min on shared disk) | OK, 5.82 s, 354 prompt / 19 completion tokens | OK, 3.13 s, 3953 prompt / 33 completion tokens | 54,070 MiB (52.8 GiB) | 75,500 MiB |

**Qwen3.8-27B required fix (important for P4/P5)**
- With `scripts/serve_vllm.sh` defaults under `MODE=fp8 MEM_UTIL=0.65`, Qwen3.8-27B failed at KV-cache init:
  `ValueError: max_num_seqs (1024) exceeds available Mamba cache blocks (443). Each decode sequence requires one Mamba cache block... Please lower max_num_seqs to at most 443 or increase gpu_memory_utilization.`
- Workaround used (no repo script modified): launched the same `vllm serve` command with identical args plus `--max-num-seqs 128`; startup and inference then succeeded. Recommend Local Agent add a `--max-num-seqs` override (e.g., 128) for the `qwen3.8-27b` profile in `scripts/serve_vllm.sh` before P4.
- All 3 models loaded with `--quantization fp8` on the fly for 27B/32B and `bf16` for 7B; `--trust-remote-code` + `--limit-mm-per-prompt {"image": 12}` + `--mm-processor-kwargs {"max_pixels": 802816}` worked as configured.
- Common non-fatal startup warnings: FlashInfer kernels disabled (`flashinfer-cubin`/`nvcc`/`ninja` absent → fallback path used); transformers deprecation warning for `min_pixels`/`max_pixels`. No errors in any server log during inference. Lingshu-32B answered the Chinese 1-image prompt in English (minor observation, not a failure).

## 6. Gate G1

**GATE G1 — PAUSED** pending User/Local Agent approval of `splits/split_v1.meta.json` and `conversion_audit.json` (in `/root/workspace/data/medical_report/`) before any `SPLIT=test` inference (Phase P4).
