# Phase P0 — Server & Dataset Reconnaissance

Date (UTC): 2026-12-17 03:36–03:39
Repo: `Snbly/medicalreport` @ `d83f9fb` (main, clean)

## 1. GPU / Driver / CUDA

| GPU | Name | Total VRAM | Used | Free | Util |
|---|---|---|---|---|---|
| 0 | NVIDIA GeForce RTX 4090 | 24564 MiB | 20018 MiB | 4066 MiB | 75% |
| 1 | NVIDIA GeForce RTX 4090 | 24564 MiB | 20466 MiB | 3618 MiB | 76% |
| 2 | NVIDIA GeForce RTX 4090 | 24564 MiB | 19928 MiB | 4156 MiB | 75% |
| 3 | NVIDIA GeForce RTX 4090 | 24564 MiB | 18476 MiB | 5608 MiB | 82% |
| 4 | NVIDIA RTX 6000D | 85651 MiB | 21475 MiB | 63569 MiB | 65% |

- Driver: `595.84`; CUDA (driver API via `nvidia-smi`): `13.2`.
- `nvcc` is not installed in the container (`nvcc: command not found`).
- `nvidia-smi` lists **no processes** inside this container, yet each GPU shows ~18–21 GiB used and 65–82% utilization — memory/compute is held by other workloads outside this container's PID namespace (GPUs are shared). At recon time the 4× RTX 4090 have only ~3.6–5.6 GiB free each; the RTX PRO 6000D has ~62 GiB free, consistent with the 60 GB immediate cap described in `CLAUDE.md` (`MEM_UTIL=0.68`).
- Host CPU/RAM: 128 logical CPUs (Intel Xeon Gold 6530), 251 GiB RAM (188 GiB available), swap 135 GiB (75 GiB used).

## 2. Disk Free Space

| Mount | Device | Size | Used | Avail | Use% |
|---|---|---|---|---|---|
| `/root/workspace` | `/dev/sdb` | 15T | 13T | **1.4T** | 91% |
| `/` (overlay, includes `/root` and `/root/miniconda3`) | overlay | 1.8T | 1.7T | **13G** | 100% |

- `/root/workspace` (largest mount) has ~1.4 TB free — sufficient for the ~139 GB model weights + ~92 GB extracted dataset + LoRA checkpoints.
- **Caution for P2**: `/root` (home, miniconda install, default pip/conda caches) is on the overlay filesystem with only ~13 GB free. In P2, create conda envs / set `CONDA_PKGS_DIRS` / `PIP_CACHE_DIR` / `TMPDIR` under `/root/workspace` (or clean up) to avoid filling the overlay. Do not write model/data/checkpoints to `/root`.

## 3. Conda Environments & Package Versions

`conda 26.1.1` at `/root/miniconda3`. Envs: `base` (active), `ctta`, `gaze`, `gazetta`, `vptta310`.

| Env | Python | torch | transformers | vllm | llamafactory | ms-swift | Others |
|---|---|---|---|---|---|---|---|
| base | 3.13.5 | 2.7.1+cu128 (`torch.cuda.is_available()==True`, CUDA 12.8) | 5.9.0 | not installed | not installed | not installed | Pillow 11.0.0, requests 2.32.3, huggingface_hub 1.16.1; jsonschema not installed |
| ctta | 3.9.7 | 1.13.1 (cu117) | — | — | — | — | Pillow 9.4.0, requests 2.23.0 |
| gaze | 3.9.16 | 1.13.1 (cu116) | — | — | — | — | Pillow 9.4.0, requests 2.29.0 |
| gazetta | 3.10.20 | 2.4.0 (cu118) | 2.1.1 (installed metadata) | — | — | — | Pillow 12.2.0, requests 2.34.2 |
| vptta310 | 3.10.19 | 2.13.0 (cu130) | 5.13.0 | — | — | — | Pillow 12.3.0, requests 2.31.0 |

- No environment currently has `vllm`, `llamafactory`, `ms-swift`, or `modelscope` installed; a dedicated env (e.g., `lingshu`, Python 3.11) is still needed in P2.

### Network Connectivity

| Target | Result |
|---|---|
| `https://pypi.tuna.tsinghua.edu.cn/simple/vllm/` | HTTP 200 in 0.33 s |
| `https://pypi.org/simple/` | HTTP 200 in 0.35 s |
| `https://modelscope.cn/` | HTTP 200 in 0.67 s |
| `https://github.com/Snbly/medicalreport` | HTTP 200 in 0.82 s; `git clone` and `git ls-remote` succeed; gh credential helper configured |
| `https://huggingface.co/` | unreachable (network unreachable / timeout) — as expected |

Tsinghua PyPI mirror is reachable; no custom `pip.conf` currently configured.

## 4. Dataset Inspection — `/root/workspace/202609.zip`

- Archive size: 90,784,472,185 bytes (~85 GiB), 1028 files + 187 dirs (1215 entries), ~91.7 GB uncompressed.
- `python3 code/inspect_dataset.py --path /root/workspace/202609.zip` → **`pipeline_ready_layout: false`**
  - `has_cases_csv: false`, `cases_csv_columns: []`, `n_cases_csv_rows: 0`
  - `has_frame_index_csv: false`, `frame_index_columns: []`, `n_frame_index_rows: 0`
  - `n_txt_reports: 0` (no `cases/*.txt` layout), `n_image_files: 845`, `image_extensions: {".jpg": 845}`
  - `tabular_or_meta_filenames: ["统计.xlsx"]`, `total_zip_files: 1028`
- `/root/workspace/medVQA/data/VQA/medical_report` **does not exist** (`/root/workspace/medVQA` not present).
- `/root/workspace/data` and `/root/workspace/models` did not exist before P0 (models dir created for the download below).

### Anonymized Internal Layout (raw vendor export)

All identifiers in the tree below are redacted (real directory/file names contain Chinese patient/report names and numeric IDs, and are **not** reproduced here):

```
<root 6-digit dir>/
  肠镜视频及报告/
    <export-dir>/
      统计.xlsx                          (1 file; 92 worksheet rows = header + 91; 114 columns)
      肠镜视频/
        <91 anonymized .mp4>             (1 video per case; 303 MB – 5.16 GB, median 757 MB)
      标记图片及报告/
        <case-dir> × 91                  (per-case dirs, names anonymized)
          <report>.txt                   (1 per case, 91 total)
          图像/
            <frame>.jpg                  (7–13 per case, median 9, total 845)
```

Exact tree depth: files at zip-path depth 4 (`统计.xlsx`), 5 (mp4), 6 (txt), 7 (jpg); max depth 7.

### Format Compatibility Verdict — **RAW EXPORT, NOT pipeline-ready**

- Does **not** follow `cases/*.txt` + `frames/*.jpg` + `labels/cases.csv` + `labels/frame_index.csv`.
- Missing: `cases/` dir, flat `frames/` dir, `labels/cases.csv`, `labels/frame_index.csv`.
- Present instead: 91 per-case report `.txt` files (UTF-8, 111–128 non-empty lines, 2.6–3.5 KB each) nested under Chinese per-case directories; 845 `.jpg` images in per-case `图像/` subdirectories; 91 `.mp4` colonoscopy videos; one vendor summary spreadsheet `统计.xlsx`.
- **A preprocessing adapter is required** to (a) map each case's `.jpg` frames into flat `frames/` + `frame_index.csv`, (b) copy/normalize report `.txt` into `cases/`, and (c) derive the 7 binary lesion labels.

### `统计.xlsx` (metadata, server-only — contains PII, never commit)

- Sheet: `Sheet1_提取`; 92 rows (header + 91 cases), 114 columns.
- Contains direct PII fields (patient name, patient ID, national ID, address, phone, etc.) and free-text clinical fields (`镜下所见`, `镜下诊断`, etc.), plus summary flags (`阳性`, `检出息肉`, `检出腺瘤`, `检出早癌`, `是否送病理`, etc.).
- **No explicit 7-label binary columns** (`polyps, hemorrhoid, diverticulosis, erosion, scar, ulcer, colitis`) exist — labels must be derived from Chinese free-text diagnosis/findings (or report text), which is part of the adapter work for the Local Agent.
- Each row corresponds to one exam; whether any patient has multiple exams cannot be determined from the spreadsheet alone without inspecting IDs server-side (not printed here).

### Image & Filename Stats (aggregate only)

- Image resolutions: **754/845 are 1920×1080 JPEG** (landscape, consistent with video keyframes); **91/845 are portrait 1238×{1366–2915} JPEG** — exactly one per case, likely report/marked-image screenshots.
- Per case: 7–13 images (median 9, mean 9.29); all 91 cases have exactly 1 `.txt` and 1 `.mp4`.
- Filenames: report `.txt` and `.jpg` filenames do **not** share a literal prefix/substring (0/91), but every image filename contains a numeric token matching a numeric token in the per-case report filename (91/91 cases have ≥1 overlapping ≥6-digit token), so case↔frame joining is feasible via a shared numeric exam/patient token; filenames also embed PII-like text and must never be published.

## 5. ModelScope Weight Download (background)

- Started in background at ~03:37 UTC:
  ```bash
  mkdir -p /root/workspace/models
  nohup python3 -u scripts/download_modelscope.py --out-dir /root/workspace/models \
    > /root/workspace/models/download.log 2>&1 &
  ```
- Running PID: `3526919` (log: `/root/workspace/models/download.log`).
- ModelScope API file-list totals (matches expected ~139 GB):

| Order | Model | Files | Size |
|---|---|---|---|
| 1 | Lingshu-7B (`lingshu-medical-mllm/Lingshu-7B`) | 22 | 16.60 GB |
| 2 | Qwen3.8-27B (`Qwen/Qwen3.8-27B`) | 33 | 55.59 GB |
| 3 | Lingshu-32B (`lingshu-medical-mllm/Lingshu-32B`) | 32 | 66.93 GB |
| | **Total** | 87 | **139.12 GB** |

- Real-time speed observed:
  - After 15 s: first `model-00001-of-00004.safetensors` at 0.11/4.97 GB (2.3%) @ **21.3 MB/s**; small config/tokenizer files already done.
  - ~25 s: 0.49/4.97 GB (9.9%) @ **23.4 MB/s**.
  - ~2 min (03:39 UTC): 1.24/4.97 GB (25.0%) @ **23.3 MB/s**, `/root/workspace/models` ~1.3 GB on disk.
- Speed is stable at ~23 MB/s → estimated ~100 min for all 139.12 GB plus SHA-256 verification time. Download is still running at handoff time; no errors so far. Disk on `/root/workspace` has ample headroom (1.4 TB avail).

## 6. Gate G0 Decision

**GATE G0 — PAUSED.** `202609.zip` is a raw vendor export and does **not** conform to the pipeline input layout (`pipeline_ready_layout: false`). Per `CLAUDE.md` §2 GATE G0, Local Agent needs to provide / patch a preprocessing adapter (`202609.zip` → `cases/*.txt` + `frames/*.jpg` + `labels/cases.csv` + `labels/frame_index.csv`) before Phase P3 can proceed. Loopback vLLM environment setup (P2) and the background ModelScope download remain in progress/unblocked.
