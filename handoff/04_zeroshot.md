# Phase P4 — Zero-Shot Direct Comparison (E1 / E2 / E3)

Date (UTC): 2026-12-17 ~08:00–08:46 (repo @ `b76f302` v2.2)
Frozen split verified before runs: `splits/split_v1.csv` SHA-256 = `1637a14efe713ca837e8507000b7815b744269fb413928cd407d46909b0597f2` (val=14, test=23; never modified).

## 1. Setup & Decisions

- **GPU check at P4 start**: GPU 4 (RTX 6000D) had ~64.8 GiB free (< 78 GiB); 4× RTX 4090 had only 0.4–5.4 GiB free each (< 21 GiB). Therefore per rule: `Qwen3.8-27B` and `Lingshu-32B` both used **`MODE=fp8 MEM_UTIL=0.65` on GPU 4** (identical precision for fairness); `Lingshu-7B` used **`MODE=bf16 MEM_UTIL=0.55` on GPU 4**.
- vLLM served strictly sequentially on `127.0.0.1` (`CUDA_VISIBLE_DEVICES=4`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`), using `scripts/serve_vllm.sh` v2.2 defaults (`--max-num-seqs 64`, `--max-model-len 32768`, `--limit-mm-per-prompt {"image": 12}`, `--max_pixels 802816`, `--trust-remote-code`). Model configs use `max_tokens=4096`. Each server was stopped cleanly before the next model; no vLLM processes remain running.
- Precision & VRAM peak (sampled every 5 s across each model's val+test session; peak GPU 4 total includes ~18–22 GiB held by other tenants):

| Model | Precision / MEM_UTIL | Peak vLLM process | Peak GPU 4 used (total) |
|---|---|---|---|
| Qwen3.8-27B (E1) | fp8 / 0.65 (GPU 4, TP=1) | 56,912 MiB (55.6 GiB) | 78,392 / 85,651 MiB |
| Lingshu-7B (E2) | bf16 / 0.55 (GPU 4, TP=1) | 49,314 MiB (48.2 GiB) | 71,636 / 85,651 MiB |
| Lingshu-32B (E3) | fp8 / 0.65 (GPU 4, TP=1) | 57,026 MiB (55.7 GiB) | 77,132 / 85,651 MiB |

## 2. Validation-set Sanity Check & Parameter Lock (SPLIT=val, 14 cases)

| Model | Config | JSON valid / schema | Chinese output check | Latency mean (median, range) | Prompt tok mean | Completion tok mean (median, total) |
|---|---|---|---|---|---|---|
| Qwen3.8-27B | default (no guided) | **14/14 = 100%**, 0 failed | findings 14/14 & impression 14/14 non-empty Chinese; 0 non-Chinese | 32.59 s (29.98, 20.98–50.09) | 7,302.6 | 515.4 (440, 7,215) |
| Lingshu-7B | default (no guided) | **12/14 = 85.7%**, 2 schema-failed (`size_mm` emitted as string `"10"` instead of number/null) → run aborted at inference step | non-empty fields all Chinese; findings non-empty 1/12, impression 10/12 | — | — | — |
| Lingshu-7B | **`--guided-json` (selected)** | **14/14 = 100%**, 0 failed | non-empty fields all Chinese (0 non-Chinese); findings non-empty 2/14, impression non-empty 8/14 (rest empty strings) | 6.52 s (5.76, 5.06–14.64) | 9,204.6 | 221.9 (194.5, 3,106) |
| Lingshu-32B | default (no guided) | **14/14 = 100%**, 0 failed | findings 14/14 & impression 14/14 non-empty Chinese; 0 non-Chinese | 30.55 s (29.05, 24.04–46.29) | 9,204.6 | 343.3 (327, 4,806) |

- **Locked configs**: Qwen3.8-27B = default; Lingshu-7B = `--guided-json` (triggered only because default val legality 85.7% < 95%); Lingshu-32B = default. No test-set tuning was performed.

### Val metrics (14 cases; 1000-iteration bootstrap, seed 20261217)

Primary classes — Precision / Recall / F1 (support):

| Model (val run) | polyp | hemorrhoid | diverticulum | erosion | scar |
|---|---|---|---|---|---|
| Qwen3.8-27B (default) | 1.000 / 0.714 / 0.833 (7) | 1.000 / 0.111 / 0.200 (9) | n/a / 0.000 / 0.000 (1) | n/a (0) | n/a (0) |
| Lingshu-7B (guided) | 0.500 / 0.143 / 0.222 (7) | n/a / 0.000 / 0.000 (9) | n/a / 0.000 / 0.000 (1) | n/a (0) | n/a (0) |
| Lingshu-32B (default) | 0.500 / 0.143 / 0.222 (7) | n/a / 0.000 / 0.000 (9) | n/a / 0.000 / 0.000 (1) | n/a (0) | n/a (0) |

Macro / Micro-F1 & bootstrap 95% CI (Micro P / R):

| Model | Macro-F1 [95% CI] | Micro-F1 [95% CI] | Micro P / R | Per-class F1 CI (polyp / hemorrhoid / diverticulum) |
|---|---|---|---|---|
| Qwen3.8-27B | 0.3444 [0.2380, 0.6364] | 0.5217 [0.3000, 0.7061] | 1.000 / 0.353 | [0.500, 1.000] / [0.000, 0.500] / [0.000, 0.000] |
| Lingshu-7B (guided) | 0.0741 [0.0000, 0.2500] | 0.1053 [0.0000, 0.3760] | 0.500 / 0.059 | [0.000, 0.615] / [0.000, 0.000] / [0.000, 0.000] |
| Lingshu-32B | 0.0741 [0.0000, 0.2500] | 0.1053 [0.0000, 0.3333] | 0.500 / 0.059 | [0.000, 0.600] / [0.000, 0.000] / [0.000, 0.000] |

Exploratory classes (val) — P / R / F1 (support):

| Model | ulcer | inflammation (colitis) |
|---|---|---|
| Qwen3.8-27B | 0.000 / n/a / n/a (0; tp0 fp1) | n/a / 0.000 / 0.000 (1; tp0 fp0 fn1) |
| Lingshu-7B (guided) | n/a (0; tp0 fp0) | n/a / 0.000 / 0.000 (1; tp0 fp0 fn1) |
| Lingshu-32B | n/a (0; tp0 fp0) | n/a / 0.000 / 0.000 (1; tp0 fp0 fn1) |

Any-mention secondary (val): identical to primary P/R/F1 for polyp/hemorrhoid/diverticulum/inflammation across all models; extra possible detections — Qwen: erosion 0/2 FP (P=0.0, R=n/a, F1=n/a), ulcer 0/2 FP (P=0.0); Lingshu-7B guided & Lingshu-32B: 0 possible cases all classes.

ROUGE-L F1 (val) — findings / impression mean (median) [95% CI]:

| Model | Findings ROUGE-L | Impression ROUGE-L |
|---|---|---|
| Qwen3.8-27B | 0.1554 (0.1569) [0.1419, 0.1688] | 0.2824 (0.3078) [0.2152, 0.3476] |
| Lingshu-7B (guided) | 0.0244 (0.0000) [0.0000, 0.0601] | 0.1335 (0.1049) [0.0657, 0.2124] |
| Lingshu-32B | 0.1946 (0.1935) [0.1761, 0.2124] | 0.2162 (0.1708) [0.1571, 0.2882] |

## 3. Test Results (SPLIT=test, 23 cases; each model evaluated once)

| Run | Locked config | JSON valid / schema | Eval cases (failed) | Latency mean (median, range) | Prompt tok mean | Completion tok mean (median, total) |
|---|---|---|---|---|---|---|
| **E1** Qwen3.8-27B | default, fp8 | **23/23 = 100%** | 23 (0) | 28.80 s (26.00, 18.74–46.03) | 7,317.7 | 447.3 (394, 10,288) |
| **E2** Lingshu-7B | `--guided-json`, bf16 | **22/23 = 95.65%** | 22 (1) | 12.58 s (11.22, 8.02–23.19) | 9,224.0 | 214.2 (192, 4,927) |
| **E3** Lingshu-32B | default, fp8 | **23/23 = 100%** | 23 (0) | 31.96 s (28.58, 24.99–50.70) | 9,224.0 | 361.8 (321, 8,321) |

- Chinese output check (test): E1 23/23 findings & impression non-empty Chinese, 0 non-Chinese; E3 23/23 both fields non-empty Chinese, 0 non-Chinese; E2 non-empty fields all Chinese (0 non-Chinese), but fields frequently empty — findings non-empty 1/22, impression non-empty 13/22.
- E2 notes: 1 test case failed schema validation (`size_mm` emitted as string `"10"` in all 3 attempts; no valid visual report written). `run_all.sh` stopped at step 3 because `run_inference.py` exits non-zero on any failure; steps 4–7 were then executed manually with the same commands (`merge_reports` non-strict → 22 merged, 1 skipped; `validate_json` → 22/22 valid; `evaluate` → 23 attempted, 22 schema-valid, 1 failed, treated as failure not negative). Metrics for E2 are computed over the 22 schema-valid cases (e.g., hemorrhoid support 14 vs 15 in split). No code or split files were modified.
- Observation for Local Agent: `--guided-json` (legacy `guided_json` request field) is not strictly enforced by vLLM 0.35 (the failing E2 test case still emitted a string `size_mm`); consider `structured_outputs`/`response_format` support if strict schema enforcement is needed in P5/P4 improvements.

### Test primary-class metrics — Precision / Recall / F1 (support)

| Model | polyp | hemorrhoid | diverticulum | erosion | scar |
|---|---|---|---|---|---|
| E1 Qwen3.8-27B | 0.857 / 0.500 / 0.632 (12) | n/a / 0.000 / 0.000 (15) | n/a / 0.000 / 0.000 (2) | n/a / 0.000 / 0.000 (1) | n/a (0) |
| E2 Lingshu-7B | 1.000 / 0.182 / 0.308 (12) | n/a / 0.000 / 0.000 (14)* | n/a / 0.000 / 0.000 (2) | n/a / 0.000 / 0.000 (1) | n/a (0) |
| E3 Lingshu-32B | 0.750 / 0.250 / 0.375 (12) | n/a / 0.000 / 0.000 (15) | n/a / 0.000 / 0.000 (2) | n/a / 0.000 / 0.000 (1) | n/a (0) |

\* E2 evaluated on 22 schema-valid cases (1 failed case excluded from support/TP/FP/FN).

Macro / Micro-F1 & bootstrap 95% CI (Micro P / R; micro tp/fp/fn):

| Run | Macro-F1 [95% CI] | Micro-F1 [95% CI] | Micro P / R (tp/fp/fn) | Per-class F1 CI (polyp / hemorrhoid / diverticulum / erosion) |
|---|---|---|---|---|
| E1 Qwen3.8-27B | 0.1579 [0.0882, 0.3046] | 0.3243 [0.1333, 0.4764] | 0.857 / 0.200 (6/1/24) | [0.333, 0.857] / [0, 0] / [0, 0] / [0, 0] |
| E2 Lingshu-7B | 0.0769 [0.0000, 0.2051] | 0.1333 [0.0000, 0.2857] | 1.000 / 0.071 (2/0/26) | [0.000, 0.615] / [0, 0] / [0, 0] / [0, 0] |
| E3 Lingshu-32B | 0.0938 [0.0000, 0.2222] | 0.1765 [0.0571, 0.3333] | 0.750 / 0.100 (3/1/27) | [0.125, 0.667] / [0, 0] / [0, 0] / [0, 0] |

### Test exploratory classes — P / R / F1 (support)

| Run | ulcer | inflammation (colitis) |
|---|---|---|
| E1 Qwen3.8-27B | 0.000 / n/a / n/a (0; tp0 fp2) | 0.000 / 0.000 / n/a (3; tp0 fp1 fn3) |
| E2 Lingshu-7B | n/a (0; tp0 fp0) | n/a / 0.000 / 0.000 (3; tp0 fp0 fn3) |
| E3 Lingshu-32B | n/a (0; tp0 fp0) | n/a / 0.000 / 0.000 (3; tp0 fp0 fn3) |

### Test any-mention secondary analysis (P / R / F1)

- E1 Qwen: polyp 0.857 / 0.500 / 0.632; hemorrhoid n/a / 0 / 0; diverticulum n/a / 0 / 0; erosion 0.000 / 0.000 / n/a (1 possible case); scar n/a; ulcer 0.000 / n/a / n/a (1 possible case, 3 FP); inflammation 0.000 / 0.000 / n/a. (Same as primary except additional possible detections on erosion/ulcer.)
- E2 Lingshu-7B: identical to primary for all classes (polyp 1.000 / 0.182 / 0.308; others 0 or n/a); 0 possible detections.
- E3 Lingshu-32B: identical to primary for all classes (polyp 0.750 / 0.250 / 0.375; others 0 or n/a); 0 possible detections.

### Test ROUGE-L F1 — mean (median) [95% CI]

| Run | Findings ROUGE-L | Impression ROUGE-L |
|---|---|---|
| E1 Qwen3.8-27B | 0.1475 (0.1475) [0.1369, 0.1579] | 0.1882 (0.1765) [0.1453, 0.2363] |
| E2 Lingshu-7B | 0.0084 (0.0000) [0.0000, 0.0251] | 0.1290 (0.1381) [0.0791, 0.1845] |
| E3 Lingshu-32B | 0.1755 (0.1895) [0.1547, 0.1949] | 0.2640 (0.2069) [0.1943, 0.3399] |

## 4. Summary Observations (aggregate only)

- Zero-shot lesion detection is weak for all three models: hemorrhoid/diverticulum/erosion recall is 0 on test for all models; only polyp has nonzero F1. E1 Qwen3.8-27B has the highest test Macro-F1 (0.158) and Micro-F1 (0.324), E3 Lingshu-32B is second (0.094 / 0.176), E2 Lingshu-7B lowest (0.077 / 0.133).
- Text similarity is modest; Lingshu-32B has the highest test findings ROUGE-L (0.176) and impression ROUGE-L (0.264), close to Qwen3.8-27B; Lingshu-7B outputs sparse `endoscopic_findings` (mostly empty strings) and lowest ROUGE-L.
- All inference was local loopback only (`data_egress=local_loopback_only`), prompt version `ca71a362130d`. Per-case artifacts remain local under `runs/` (not committed).
