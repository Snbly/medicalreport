# Phase P5a — Lingshu-7B LoRA Pilot (E4)

Date (UTC): 2026-12-18 (queue completed 03:45 UTC)
Frozen split verified: `splits/split_v1.csv` SHA-256 = `1637a14efe713ca837e8507000b7815b744269fb413928cd407d46909b0597f2` (train=54 / val=14 / test=23, never modified).
SFT data: `code/build_sft_data.py` → 54 train / 14 val, zero test leakage verified, all assistant targets schema-valid.

## 1. Training Configuration & Summary

| Item | Value |
|---|---|
| Base model | `/root/workspace/models/Lingshu-7B` (Qwen2.5-VL) |
| Method | LoRA (bf16), `tuner_type=lora` (ms-swift 4.6.2 default), rank 16 / alpha 32 / dropout 0.05, `all-linear` targets, ViT frozen, aligner tuned |
| Templates / processing | `--template qwen2_5_vl`, max_length 16384, max_pixels 589824, max 12 frames per case |
| Schedule | 4 epochs, per-device batch 1, grad accum 8 → 28 optimizer steps, LR 1e-4 cosine, warmup 0.1, eval/save per epoch |
| Best-checkpoint selection | Strictly on val `eval_loss` (`--load_best_model_at_end true --metric_for_best_model eval_loss`); selected `checkpoint-28` |
| Val eval_loss / token acc | epoch1 0.7222 / 0.8525 → epoch2 0.2358 / 0.9497 → epoch3 0.1717 / 0.9643 → **epoch4 0.1653 / 0.9651 (best)** |
| Runtime | 2,778 s wall (~46 min); training runtime 2,052 s |
| Training memory | 30.27 GiB (ms-swift reported, GPU 4) |
| Served for inference | vLLM 0.35, base `Lingshu-7B` bf16 (`MEM_UTIL=0.55`) + LoRA adapter (`checkpoint-28`), `--max-num-seqs 64`, GPU 4, local loopback only |

- Compatibility note (no repo scripts modified; handled in local queue): `train_lora.sh` as written passes `--train_type lora` (removed in ms-swift 4.6.2) and omits `--template qwen2_5_vl` (required for Lingshu auto-match); `serve_vllm.sh` with `LORA_PATH` conflicts when LoRA module name equals served base model name, so base was served as `lingshu-7b-base` and LoRA registered as `lingshu-7b`.

## 2. Val Results (14 cases, SPLIT=val)

- JSON legality: **14/14 (100%)**, 0 failures; all findings/impression non-empty Chinese (14/14).
- Primary classes P / R / F1 (support):
  - polyp: 0.500 / 0.286 / 0.364 (7)
  - hemorrhoid: 0.615 / 0.889 / 0.727 (9)
  - diverticulum: n/a / 0.000 / 0.000 (1)
  - erosion / scar: support 0 (n/a)
- Macro-F1 **0.364** [95% CI 0.249, 0.780]; Micro-F1 **0.588** [0.375, 0.769] (P=0.588, R=0.588)
- Exploratory: ulcer P=0.000 (2 FP, support 0); inflammation R=0.000 (1 FN, support 1)
- ROUGE-L: findings mean 0.943 (median 0.985) [0.905, 0.976]; impression mean 0.543 (median 0.536) [0.413, 0.687]
- Latency mean 16.59 s (median 17.27); prompt tokens mean 9,204.6; completion tokens mean 308.0 (median 309, total 4,312)

## 3. Test Results — E4 (23 cases, SPLIT=test, evaluated once)

Run: `E4_lingshu7b_lora_test`; vLLM peak process memory **49,920 MiB (48.8 GiB)**, peak GPU 4 total 70,480 MiB (other tenants included).

- JSON legality: **22/23 = 95.65%** (1 case parse-failed: model generation hit `max_tokens=4096` and was truncated mid-JSON; raw response preserved). `run_all.sh` stopped at inference (rc=3); remaining steps completed via non-strict merge (22 merged, 1 skipped), validation and evaluation treating the missing case as failure, not negative. Metrics are computed over the 22 schema-valid cases (note: `support` columns count all target-split labels, e.g., hemorrhoid support 15 vs tp+fp+fn = 14).
- All findings/impression in the 22 valid reports are non-empty Chinese.

| Test metric | E2 Zero-Shot | **E4 LoRA** |
|---|---|---|
| JSON legality | 22/23 (95.65%) | 22/23 (95.65%) |
| Polyp P / R / F1 | 1.000 / 0.182 / 0.308 | **0.727 / 0.727 / 0.727** |
| Hemorrhoid P / R / F1 | n/a / 0.000 / 0.000 | **0.765 / 0.929 / 0.839** |
| Diverticulum P / R / F1 | n/a / 0.000 / 0.000 | n/a / 0.000 / 0.000 |
| Erosion P / R / F1 | n/a / 0.000 / 0.000 | n/a / 0.000 / 0.000 |
| Macro-F1 [95% CI] | 0.077 [0.000, 0.205] | **0.391 [0.325, 0.753]** |
| Micro-F1 [95% CI] (P / R) | 0.133 [0.000, 0.286] (1.000 / 0.071) | **0.750 [0.600, 0.866]** (0.750 / 0.750) |
| Per-class F1 CI (polyp / hemorrhoid) | [0.000, 0.615] / [0, 0] | [0.470, 0.909] / [0.687, 0.953] |
| Findings ROUGE-L mean (median) [95% CI] | 0.008 (0.000) [0.000, 0.025] | **0.904 (0.977) [0.833, 0.966]** |
| Impression ROUGE-L mean (median) [95% CI] | 0.129 (0.138) [0.079, 0.185] | **0.517 (0.438) [0.401, 0.634]** |
| Latency mean (median) | 12.58 s (11.22) | 21.69 s (17.14) |
| Completion tokens mean (median, total) | 214.2 (192, 4,927) | 456.5 (309, 10,499) |
| Prompt tokens mean | 9,224.0 | 9,224.0 |

- Exploratory: ulcer P=0.000 (2 FP, support 0); inflammation R=0.000 (3 FN, support 3; no TP).
- Any-mention secondary analysis equals primary detection for all classes (no extra possible-only detections).

## 4. Notes

- LoRA substantially improves polyp and especially hemorrhoid detection plus Chinese report text fidelity vs zero-shot E2; `diverticulum` / `erosion` remain 0 recall (very few positives) and `inflammation` remains missed.
- The one truncated test output indicates `max_tokens=4096` can be reached for verbose generations; consider guided/structured decoding or higher token budget only if approved before any future comparison (test was not re-run to preserve single-evaluation protocol).
- Per-case outputs remain local under `runs/`; aggregate results only are reported here. Artifacts: `runs/lora_lingshu7b/` (best → checkpoint-28), `runs/val_lora_lingshu7b/`, `runs/E4_lingshu7b_lora_test/`.
