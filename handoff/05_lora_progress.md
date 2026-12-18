# Phase P5 LoRA / QLoRA — Interim Progress Report (E5 Qwen3.8-27B Complete)

Date (UTC): 2026-12-18 01:46 (interim snapshot; queue still running)
Frozen split verified at queue start: `splits/split_v1.csv` SHA-256 = `1637a14efe713ca837e8507000b7815b744269fb413928cd407d46909b0597f2` (train=54 / val=14 / test=23).
SFT data: `code/build_sft_data.py` → 54 train / 14 val, zero test leakage verified, all targets schema-valid.

## 1. Queue Execution Strategy (Detached / Persistent)

A persistent queue (`/root/workspace/p5/scripts/queue.py`, PID `3918822`, own session via `setsid nohup`) runs jobs sequentially on GPU 4 (RTX 6000D, 60 GB cap) with per-job logs and resumable state (`/root/workspace/p5/status/queue_state.json`). Order:

1. `qwen38_27b_train` — Qwen3.8-27B 4-bit QLoRA — **DONE**
2. `qwen38_27b_eval` — val check + E5 test (fp8 base + LoRA adapter) — **DONE**
3. `lingshu32b_train` — Lingshu-32B 4-bit QLoRA — **RUNNING** (step 18/28 at snapshot)
4. `lingshu32b_eval` — val check + E6 test — pending
5. `lingshu7b_train` — Lingshu-7B bf16 LoRA pilot — pending
6. `lingshu7b_eval` — val check + E4 test — pending

Smoke tests (tiny 2-train/1-val 1-step runs + synthetic-image vLLM LoRA serving) passed for all three models before launching the queue.

### Compatibility findings for Local Agent (repo files not modified)

- `scripts/train_lora.sh` passes `--train_type lora`, which ms-swift 4.6.2 no longer accepts (`remaining_argv` error; LoRA is default `tuner_type=lora`). Lingshu-7B/32B also require explicit `--template qwen2_5_vl` (auto-match is ambiguous with `mimo_vl`). The queue script reproduces the same hyperparameters with these fixes plus `--load_best_model_at_end true --metric_for_best_model eval_loss --save_total_limit 4 --create_checkpoint_symlink true --add_version false`.
- `scripts/serve_vllm.sh` with `LORA_PATH` fails in vLLM 0.35 because the LoRA module name equals `--served-model-name` (`adapter conflicts with a served base model`). Workaround in queue: serve base as `<model>-base` and register LoRA module under `<model>` (matching `configs/models/*.json` model name), enabling `--enable-lora --max-lora-rank 32`.
- `queue.py` had a bookkeeping-only `NameError` (`save_status`) after the Qwen eval had already completed rc=0 and stopped vLLM; fixed, state reconciled, queue resumed.

## 2. Qwen3.8-27B 4-bit QLoRA Training Summary

| Setting | Value |
|---|---|
| Method | 4-bit NF4 QLoRA (`--quant_method bnb --quant_bits 4`), LoRA rank 16 / alpha 32 / dropout 0.05, all-linear targets, ViT frozen, aligner tuned |
| Data | 54 train / 14 val cases (same system/user prompt as zero-shot, max 12 frames, max_pixels 589824, max_length 16384) |
| Schedule | 4 epochs, batch 1, grad accum 8 → 28 optimizer steps, LR 1e-4 cosine, warmup 0.1, eval/save per epoch |
| Runtime | 9,065 s (~2 h 31 min training; 9,567 s wall incl. load/checkpoint) |
| Training memory | 38.15 GiB (reported by ms-swift, GPU 4) |
| Val eval_loss / token acc | epoch1 0.3445 / 0.9195 → epoch2 0.1352 / 0.9698 → epoch3 0.1130 / 0.9734 → **epoch4 0.1095 / 0.9750 (best)** |
| Selected checkpoint | `runs/qlora_qwen38_27b/best` → `checkpoint-28` (strictly by val eval_loss) |

## 3. E5 Qwen3.8-27B QLoRA Results (val + test)

Inference: vLLM 0.35, `MODE=fp8 MEM_UTIL=0.65`, TP=1 on GPU 4, `--max-num-seqs 64`, max_tokens 4096, identical prompts/config to P4 zero-shot. Data egress: local loopback only. Val/test each run once; test run `E5_qwen38_27b_qlora_test`.

| Metric | Val (14 cases) | Test (23 cases) |
|---|---|---|
| JSON legal / schema valid | 14/14 (100%), 0 failed | 23/23 (100%), 0 failed |
| Polyp P / R / F1 (support) | 1.000 / 0.857 / 0.923 (7) | 0.769 / 0.833 / **0.800** (12) |
| Hemorrhoid P / R / F1 (support) | 0.643 / 1.000 / 0.783 (9) | 0.652 / 1.000 / **0.789** (15) |
| Diverticulum P / R / F1 (support) | 0.000 / 0.000 / n/a (1; 7 FP) | 0.000 / 0.000 / n/a (2; 4 FP) |
| Erosion P / R / F1 (support) | n/a (0) | n/a / 0.000 / 0.000 (1) |
| Scar | n/a (0) | n/a (0) |
| Macro-F1 [95% CI] | 0.853 [0.717, 0.940] | **0.530 [0.434, 0.870]** |
| Micro-F1 [95% CI] (P / R) | 0.682 [0.526, 0.816] (0.556 / 0.882) | **0.714 [0.567, 0.838]** (0.625 / 0.833) |
| Per-class F1 CI (test: polyp / hemorrhoid / diverticulum / erosion) | [0.667, 1.000] / [0.526, 0.923] / n/a / n/a | [0.571, 0.938] / [0.606, 0.905] / [0, 0] / [0, 0] |
| Exploratory: ulcer | support 0 | support 0 |
| Exploratory: inflammation (colitis) | support 1, P 0.000 / R 0.000 (1 FP, 1 FN) | support 3, P 0.000 / R 0.000 (4 FP, 3 FN) |
| Any-mention secondary | identical to primary for polyp/hemorrhoid/diverticulum/inflammation | identical to primary for all classes |
| Findings ROUGE-L mean (median) [95% CI] | 0.812 (0.914) [0.688, 0.916] | **0.790 (0.920) [0.696, 0.883]** |
| Impression ROUGE-L mean (median) [95% CI] | 0.394 (0.314) [0.294, 0.498] | **0.428 (0.333) [0.340, 0.520]** |
| Latency mean (median, range) | 27.36 s (25.29, 23.17–40.27) | 26.00 s (25.21, 18.68–36.02) |
| Prompt / completion tokens (mean) | 7,302.6 / 362.1 (completion total 5,069) | 7,317.7 / 340.4 (completion total 7,828) |
| Output language | all findings & impression non-empty Chinese (14/14) | all findings & impression non-empty Chinese (23/23) |
| Peak vLLM process / GPU 4 total memory (val+test session) | — | 55,938 MiB (54.6 GiB) / 76,970 MiB (75.2 GiB incl. other tenants) |

### Comparison with Zero-Shot (E1 Qwen3.8-27B, same test split)

| Test metric | E1 Zero-Shot | E5 QLoRA | Change |
|---|---|---|---|
| JSON legality | 23/23 (100%) | 23/23 (100%) | same |
| Macro-F1 [95% CI] | 0.158 [0.088, 0.305] | **0.530 [0.434, 0.870]** | +0.372 |
| Micro-F1 [95% CI] | 0.324 [0.133, 0.476] | **0.714 [0.567, 0.838]** | +0.390 |
| Polyp F1 | 0.632 | **0.800** | +0.168 |
| Hemorrhoid F1 | 0.000 | **0.789** | +0.789 |
| Findings ROUGE-L | 0.147 | **0.790** | +0.643 |
| Impression ROUGE-L | 0.188 | **0.428** | +0.240 |
| Mean latency | 28.80 s | 26.00 s | −2.8 s |
| Mean completion tokens | 447.3 | 340.4 | −106.9 |

- Major gains in polyp/hemorrhoid case-level detection and report text similarity; test schema validity and Chinese completeness remain 100%.
- Remaining weak spots: `diverticulum` and `erosion` still 0 recall (very few positives + false positives from hemorrhoid-related findings); exploratory `inflammation` 0 recall with 4 FP; test CI intervals still wide (n=23).

## 4. Ongoing Queue Status (snapshot 2026-12-18 01:46 UTC)

- `lingshu32b_train`: in progress, epoch/step **18/28** (~53 min elapsed at snapshot; ~176–185 s/step); log `/root/workspace/p5/logs/lingshu32b_train.log`.
- `lingshu32b_eval`, `lingshu7b_train`, `lingshu7b_eval`: queued sequentially in the same detached process.
- All queued jobs use the same frozen split and SFT data; no hyperparameter or split changes after seeing test results.
- Per-case artifacts remain local under `runs/`; this handoff contains aggregate metrics only.

Final `handoff/05a_pilot.md` (E4) and `handoff/05b_lora.md` (E5+E6) will be written after the queue completes.
