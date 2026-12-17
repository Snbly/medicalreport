#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Download Lingshu-7B, Qwen3.8-27B, and Lingshu-32B from domestic ModelScope CDN (modelscope.cn).

Features:
- Pure Python stdlib (no extra SDK required; works directly on domestic-only Linux servers or Windows).
- HTTP Range resume support (never pre-allocates fake sparse files; disk size = real downloaded bytes).
- Real-time throughput (MB/s) and SHA-256 verification for every file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import time
import urllib.parse
import urllib.request

MODELS = {
    "lingshu-7b": ("lingshu-medical-mllm/Lingshu-7B", "Lingshu-7B"),
    "qwen3.8-27b": ("Qwen/Qwen3.8-27B", "Qwen3.8-27B"),
    "lingshu-32b": ("lingshu-medical-mllm/Lingshu-32B", "Lingshu-32B"),
}


def list_modelscope_files(repo_id: str) -> list[dict]:
    url = f"https://modelscope.cn/api/v1/models/{repo_id}/repo/files?Revision=master&Recursive=true"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if data.get("Code") != 200:
        raise RuntimeError(f"ModelScope API error for {repo_id}: {data}")
    files = [f for f in data["Data"]["Files"] if f.get("Type") != "tree"]
    return files


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(repo_id: str, file_info: dict, dest: pathlib.Path) -> None:
    rel_path = file_info["Path"]
    expected_size = int(file_info.get("Size") or 0)
    expected_sha = (file_info.get("Sha256") or "").strip().lower()

    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == expected_size:
        if not expected_sha or sha256_file(dest) == expected_sha:
            print(f"  [SKIP] {rel_path} ({expected_size / 1e6:.1f} MB already verified)", flush=True)
            return
        dest.unlink()

    part = dest.with_suffix(dest.suffix + ".part")
    encoded_path = urllib.parse.quote(rel_path)
    dl_url = f"https://modelscope.cn/api/v1/models/{repo_id}/repo?Revision=master&FilePath={encoded_path}"

    for attempt in range(1, 6):
        offset = part.stat().st_size if part.exists() else 0
        if expected_size and offset > expected_size:
            part.unlink()
            offset = 0
        headers = {"User-Agent": "Mozilla/5.0"}
        if offset > 0:
            headers["Range"] = f"bytes={offset}-"

        t0 = time.time()
        t_last = t0
        bytes_since_last = 0
        try:
            req = urllib.request.Request(dl_url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as resp:
                status = getattr(resp, "status", 200)
                mode = "ab" if (offset > 0 and status == 206) else "wb"
                if mode == "wb":
                    offset = 0
                cur = offset
                with part.open(mode) as out_f:
                    while True:
                        chunk = resp.read(4 * 1024 * 1024)
                        if not chunk:
                            break
                        out_f.write(chunk)
                        cur += len(chunk)
                        bytes_since_last += len(chunk)
                        now = time.time()
                        if now - t_last >= 5.0 and expected_size > 10 * 1024 * 1024:
                            speed = bytes_since_last / (now - t_last) / (1024 * 1024)
                            pct = (100.0 * cur / expected_size) if expected_size else 0.0
                            print(
                                f"  [DL]   {rel_path}: {cur / 1e9:.2f}/{expected_size / 1e9:.2f} GB "
                                f"({pct:.1f}%) @ {speed:.1f} MB/s",
                                flush=True,
                            )
                            t_last = now
                            bytes_since_last = 0

            if expected_size and part.stat().st_size != expected_size:
                raise RuntimeError(f"size mismatch: got {part.stat().st_size}, expected {expected_size}")
            if expected_sha and expected_size > 0:
                actual_sha = sha256_file(part)
                if actual_sha != expected_sha:
                    part.unlink()
                    raise RuntimeError(f"SHA256 mismatch on {rel_path}: {actual_sha} != {expected_sha}")
            part.replace(dest)
            dt = max(time.time() - t0, 0.01)
            print(f"  [DONE] {rel_path} ({expected_size / 1e6:.1f} MB in {dt:.1f}s)", flush=True)
            return
        except Exception as exc:  # noqa: BLE001
            print(f"  [WARN] {rel_path} attempt {attempt}/5 failed: {exc}", flush=True)
            time.sleep(min(5 * attempt, 20))

    raise SystemExit(f"FAILED to download {repo_id}:{rel_path} after 5 attempts")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/root/workspace/models",
                    help="target models root directory (e.g. /root/workspace/models or E:\\models)")
    ap.add_argument("--models", default="lingshu-7b,qwen3.8-27b,lingshu-32b",
                    help="comma-separated model keys to download")
    args = ap.parse_args()

    out_root = pathlib.Path(args.out_dir).resolve()
    wanted = [m.strip().lower() for m in args.models.split(",") if m.strip()]
    for key in wanted:
        if key not in MODELS:
            raise SystemExit(f"unknown model key {key!r}; choose from {list(MODELS)}")
        repo_id, folder = MODELS[key]
        print(f"=== Fetching file list from ModelScope: {repo_id} ===", flush=True)
        files = list_modelscope_files(repo_id)
        total_gb = sum(int(f.get("Size") or 0) for f in files) / 1e9
        print(f"=== Downloading {len(files)} files ({total_gb:.2f} GB) -> {out_root / folder} ===", flush=True)
        for fi in files:
            download_file(repo_id, fi, out_root / folder / fi["Path"])
    print("=== ALL REQUESTED MODELS DOWNLOADED & SHA256-VERIFIED ===", flush=True)


if __name__ == "__main__":
    main()
