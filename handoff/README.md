# Server ↔ Local Agent Handoff Directory

Place phase completion summaries here (`00_recon.md`, `02_serving.md`, `03_split.md`, `04_zeroshot.md`, `05a_pilot.md`, `05b_lora.md`).

**Rules for all files in `handoff/`**:
- Aggregate counts, metrics, confidence intervals, VRAM usage, latency, and error traces ONLY.
- **NO** patient names, case IDs, raw report text, per-case CSV tables, or images.
- Run `python3 scripts/check_public_repo_safety.py` before committing.
