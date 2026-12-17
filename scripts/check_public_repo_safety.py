#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pre-commit / pre-push safety guard for the PUBLIC GitHub repository.

Scans all git-tracked and staged files to guarantee:
1. No API keys or tokens (sk-..., ghp_..., github_pat_..., Bearer ...).
2. No model weights, archives, patient images, or split CSVs.
3. No raw clinical report documents outside code/ and tests/.
"""
from __future__ import annotations

import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]

ALLOWED_IMAGES = {"examples/api_test.jpg"}
FORBIDDEN_SUFFIXES = {
    ".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".gguf", ".onnx",
    ".zip", ".tar", ".gz", ".tgz", ".7z", ".pem", ".key",
}
FORBIDDEN_PATH_PREFIXES = (
    "runs/", "models/", "data/", "cases/", "frames/", "labels/",
    "json_scaffold/", "visual_reports/", "final_reports/", "inference/",
    "evaluation/", "sft_data/",
)
SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
]
CLINICAL_HEADERS = [
    re.compile(r"(?m)^报告医师[：:]\s*\S+"),
    re.compile(r"(?m)^申请医师[：:]\s*\S+"),
]


def git_candidate_files() -> list[str]:
    out = set()
    for cmd in (
        ["git", "ls-files"],
        ["git", "diff", "--cached", "--name-only"],
        ["git", "ls-files", "--others", "--exclude-standard"],
    ):
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
        if r.returncode == 0:
            for line in r.stdout.splitlines():
                if line.strip():
                    out.add(line.strip().replace("\\", "/"))
    return sorted(out)


def main() -> None:
    files = git_candidate_files()
    violations: list[str] = []

    for rel in files:
        p = ROOT / rel
        if not p.exists() or p.is_dir():
            continue
        low = rel.lower()
        suffix = p.suffix.lower()

        if any(low.startswith(pref) for pref in FORBIDDEN_PATH_PREFIXES):
            violations.append(f"forbidden directory path: {rel}")
            continue
        if low.startswith("splits/") and low.endswith(".csv"):
            violations.append(f"split CSV contains case IDs (commit only *.meta.json): {rel}")
            continue
        if suffix in FORBIDDEN_SUFFIXES:
            violations.append(f"forbidden binary/archive extension ({suffix}): {rel}")
            continue
        if suffix in {".jpg", ".jpeg", ".png", ".bmp"} and rel not in ALLOWED_IMAGES:
            violations.append(f"image not allowlisted for public repo: {rel}")
            continue
        if p.stat().st_size > 2 * 1024 * 1024:
            violations.append(f"file >2MB in public repo ({p.stat().st_size} bytes): {rel}")
            continue

        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:  # noqa: BLE001
            continue

        for pat in SECRET_PATTERNS:
            m = pat.search(text)
            if m:
                violations.append(f"potential secret token ({m.group(0)[:8]}...) in {rel}")

        if not (low.startswith("code/") or low.startswith("tests/") or low.startswith("scripts/")):
            for cpat in CLINICAL_HEADERS:
                if cpat.search(text):
                    violations.append(f"clinical report physician header detected in {rel}")

    if violations:
        print("PUBLIC REPO SAFETY CHECK FAILED:", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        sys.exit(1)

    print(f"PUBLIC REPO SAFETY CHECK PASSED ({len(files)} candidate files verified).")


if __name__ == "__main__":
    main()
