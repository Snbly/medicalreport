# Phase P5b — Main QLoRA Comparison: Qwen3.8-27B (E5) & Lingshu-32B (E6)

Date (UTC): 2026-12-18 (queue completed 03:45 UTC; no residual vLLM/training processes)
Frozen split verified: `splits/split_v1.csv` SHA-256 = `1637a14efe713ca837e8507000b7815b744269fb413928cd407d46909b0597f2` (train=54 / val=14 / test=23, never modified).
SFT data: 54 train / 14 val, zero test leakage verified; all target JSONs schema-valid.

Both large models were trained with 4-bit QLoRA on GPU 4 (RTX PRO 6000D) using identical hyperparameters, best checkpoint selected strictly on val `eval_loss`, then served with vLLM `MODE=fp8 MEM_UTIL=0.65` (same precision as zero-shot E1/E3) + LoRA adapter for val verification and a single test evaluation.

## 1. Training Summaries

| Item | Qwen3.8-27B QLoRA | Lingshu-32B QLoRA |
|---|---|---|
| Base model | `/root/workspace/models/Qwen3.8-27B` (Qwen3.5 arch) | `/root/workspace/models/Lingshu-32B` (Qwen2.5-VL) |
| Method | 4-bit NF4 bnb QLoRA, rank 16 / alpha 32 / dropout 0.05, all-linear, ViT frozen, aligner tuned | same |
| Template | auto `qwen3_8` | `qwen2_5_vl` |
| Data processing | 54 train / 14 val, max 12 frames, max_pixels 589824, max_length 16384 | same |
| Schedule | 4 epochs, bs 1, grad accum 8 → 28 steps, LR 1e-4 cosine, warmup 0.1, eval/save per epoch | same |
| Best checkpoint (val eval_loss) | checkpoint-28 (epoch 4) | checkpoint-28 (epoch 4) |
| Val eval_loss / token acc (ep1→ep4) | 0.3445/0.9195 → 0.1352/0.9698 → 0.1130/0.9734 → **0.1095/0.9750** | 0.5636/0.8748 → 0.1718/0.9643 → 0.1324/0.9708 → **0.1283/0.9717** |
| Training runtime (train / wall) | 9,065 s / 9,567 s (~2 h 39 min wall) | 5,107 s / 5,470 s (~1 h 31 min wall) |
| Training memory (ms-swift reported) | 38.15 GiB | 43.84 GiB |
| Inference serving peak (val+test) | vLLM 55,938 MiB (54.6 GiB); GPU 4 total 76,970 MiB | vLLM 54,796 MiB (53.5 GiB); GPU 4 total 75,358 MiB |

Compatibility notes (no repo scripts modified; handled in the local queue script):
- ms-swift 4.6.2 removed `--train_type lora` (`tuner_type=lora` is default); Lingshu-7B/32B need explicit `--template qwen2_5_vl` (auto-match ambiguous with `mimo_vl`).
- vLLM 0.35 rejects a LoRA module whose name equals `--served-model-name`; base served as `<model>-base`, adapter registered as `<model>` (matching `configs/models/*.json`).
- Queue ran detached via `setsid nohup` on GPU 4 sequentially: Qwen train → E5 eval → Lingshu-32B train → E6 eval → Lingshu-7B pilot → E4 eval. One bookkeeping-only NameError in the queue wrapper after Qwen eval completed was fixed and state reconciled; it did not affect results.

## 2. Validation Results (14 cases each)

| Metric | Qwen3.8-27B (val_qlora_qwen38_27b) | Lingshu-32B (val_qlora_lingshu32b) |
|---|---|---|
| JSON legality | 14/14 (100%) | 14/14 (100%) |
| Polyp P / R / F1 | 1.000 / 0.857 / 0.923 (7) | 0.500 / 1.000 / 0.667 (7) |
| Hemorrhoid P / R / F1 | 0.643 / 1.000 / 0.783 (9) | 0.667 / 0.889 / 0.762 (9) |
| Diverticulum | 0.000 R (1; 7 FP) | 0.000 R (1) |
| Macro-F1 [95% CI] | 0.853 [0.717, 0.940] | 0.476 [0.358, 0.836] |
| Micro-F1 [95% CI] (P/R) | 0.682 [0.526, 0.816] (0.556/0.882) | 0.698 [0.513, 0.851] (0.577/0.882) |
| Findings ROUGE-L mean (median) [CI] | 0.812 (0.914) [0.688, 0.916] | 0.941 (0.969) [0.904, 0.973] |
| Impression ROUGE-L mean (median) [CI] | 0.394 (0.314) [0.294, 0.498] | 0.379 (0.369) [0.315, 0.450] |
| Latency mean (median) | 27.36 s (25.29) | 31.25 s (32.00) |
| Completion tokens mean (median, total) | 362.1 (331, 5,069) | 292.4 (305, 4,094) |
| Output language | findings/impression 14/14 non-empty Chinese | findings/impression 14/14 non-empty Chinese |

Exploratory (val): Qwen inflammation R=0 (1 FN, 1 FP), ulcer support 0; Lingshu-32B inflammation R=0 (1 FN), ulcer support 0. Any-mention secondary = primary for all classes.

## 3. Test Results — E5 (Qwen3.8-27B) & E6 (Lingshu-32B) vs Zero-Shot (23 cases, evaluated once)

Runs: `E5_qwen38_27b_qlora_test`, `E6_lingshu32b_qlora_test`. Both: JSON legality **23/23 (100%)**, 0 failures; all findings/impression non-empty Chinese (23/23).

| Test metric | E1 Zero-Shot (Qwen) | **E5 QLoRA (Qwen)** | E3 Zero-Shot (Lingshu-32B) | **E6 QLoRA (Lingshu-32B)** |
|---|---|---|---|---|
| JSON legality | 23/23 (100%) | 23/23 (100%) | 23/23 (100%) | 23/23 (100%) |
| Polyp P / R / F1 | 0.857 / 0.500 / 0.632 | **0.769 / 0.833 / 0.800** | 0.750 / 0.250 / 0.375 | **0.524 / 0.917 / 0.667** |
| Hemorrhoid P / R / F1 | n/a / 0.000 / 0.000 | **0.652 / 1.000 / 0.789** | n/a / 0.000 / 0.000 | **0.706 / 0.800 / 0.750** |
| Diverticulum P / R / F1 | n/a / 0.000 / 0.000 | n/a / 0.000 / 0.000 | n/a / 0.000 / 0.000 | n/a / 0.000 / 0.000 |
| Erosion P / R / F1 | n/a / 0.000 / 0.000 | n/a / 0.000 / 0.000 | n/a / 0.000 / 0.000 | n/a / 0.000 / 0.000 |
| Scar | support 0 | support 0 | support 0 | support 0 |
| Macro-F1 [95% CI] | 0.158 [0.088, 0.305] | **0.530 [0.434, 0.870]** | 0.094 [0.000, 0.222] | **0.354 [0.289, 0.695]** |
| Micro-F1 [95% CI] | 0.324 [0.133, 0.476] | **0.714 [0.567, 0.838]** | 0.176 [0.057, 0.333] | **0.676 [0.540, 0.800]** |
| Micro P / R | 0.857 / 0.200 | 0.625 / 0.833 | 0.750 / 0.100 | 0.605 / 0.767 |
| Per-class F1 CI (polyp / hemorrhoid) | [0.333,0.857] / [0,0] | [0.571,0.938] / [0.606,0.905] | [0.125,0.667] / [0,0] | [0.429,0.833] / [0.552,0.895] |
| Findings ROUGE-L mean (median) [CI] | 0.147 (0.147) [0.137, 0.158] | **0.790 (0.920) [0.696, 0.883]** | 0.176 (0.189) [0.155, 0.195] | **0.882 (0.969) [0.803, 0.950]** |
| Impression ROUGE-L mean (median) [CI] | 0.188 (0.176) [0.145, 0.236] | **0.428 (0.333) [0.340, 0.520]** | 0.264 (0.207) [0.194, 0.340] | **0.395 (0.343) [0.332, 0.460]** |
| Exploratory ulcer | support 0 | support 0 | support 0 | support 0 |
| Exploratory inflammation (support 3) | P 0.000 / R 0.000 (1 FP, 3 FN) | P 0.000 / R 0.000 (4 FP, 3 FN) | P 0.000 / R 0.000 (0 FP, 3 FN) | P n/a / R 0.000 (0 FP, 3 FN) |
| Any-mention secondary | same as primary | same as primary | same as primary | same as primary |
| Latency mean (median, range) | 28.80 s (26.00, 18.74–46.03) | 26.00 s (25.21, 18.68–36.02) | 31.96 s (28.58, 24.99–50.70) | 30.54 s (31.70, —) |
| Prompt tokens mean | 7,317.7 | 7,317.7 | 9,224.0 | 9,224.0 |
| Completion tokens mean (median, total) | 447.3 (394, 10,288) | 340.4 (329, 7,828) | 361.8 (321, 8,321) | 283.3 (305, 6,515) |
| Peak vLLM process / GPU 4 total | 56,912 MiB / 78,392 MiB | 55,938 MiB / 76,970 MiB | 57,026 MiB / 77,132 MiB | 54,796 MiB / 75,358 MiB |

### Aggregate comparison across all tuned models (test 23 cases)

| Model | Macro-F1 | Micro-F1 | Findings ROUGE-L | Impression ROUGE-L | Legality |
|---|---|---|---|---|---|
| E5 Qwen3.8-27B QLoRA | **0.530** | **0.714** | 0.790 | **0.428** | 100% |
| E4 Lingshu-7B LoRA | 0.391 | **0.750** | **0.904** | **0.517** | 95.65% (1 truncation) |
| E6 Lingshu-32B QLoRA | 0.354 | 0.676 | 0.882 | 0.395 | 100% |

- All fine-tuned models show large gains over their zero-shot counterparts in polyp/hemorrhoid F1 and Chinese report ROUGE-L; `diverticulum` and `erosion` remain 0 recall across all models (extremely few positives), and exploratory `ulcer`/`inflammation` remain undetected.
- E4 (Lingshu-7B) had 1/23 test output truncated at `max_tokens=4096` (parse failure); fine-tuned E5/E6 were 100% schema-valid. No test re-runs were performed (single-evaluation protocol preserved); E4 metrics reflect the 22 schema-valid cases with non-strict merge fallback.
- Test set is small (n=23, rare-class support 0–2), so 95% CIs are wide; differences between fine-tuned models should be interpreted with caution.
- Per-case outputs remain local under `runs/`; aggregate results only are reported here. Artifacts: `runs/qlora_qwen38_27b/`, `runs/qlora_lingshu32b/`, `runs/lora_lingshu7b/` and matching `val_*` / `E4_*` / `E5_*` / `E6_*` run directories under `/root/workspace/medicalreport/runs/`.
