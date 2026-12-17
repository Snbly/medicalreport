#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Summarize raw inference records: latency, tokens, failures, model name."""
from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from common import PACKAGE_ROOT, dump_json, load_split_rows, parse_split_spec  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(PACKAGE_ROOT))
    ap.add_argument("--split-file", default=None)
    ap.add_argument("--split", default="all")
    args = ap.parse_args()

    out = pathlib.Path(args.out).resolve()
    wanted = parse_split_spec(args.split)
    split_map = load_split_rows(pathlib.Path(args.split_file)) if args.split_file else None
    if wanted is not None and split_map is None:
        raise SystemExit(f"--split {args.split!r} requires --split-file")

    raw_dir = out / "inference" / "raw_responses"
    vis_dir = out / "visual_reports"
    raw_files = sorted(raw_dir.glob("*.json")) if raw_dir.exists() else []
    if split_map is not None and wanted is not None:
        raw_files = [
            p for p in raw_files
            if p.stem in split_map and (
                (split_map[p.stem].get("split") or "").strip().lower() in wanted
                or f"fold_{(split_map[p.stem].get('fold') or '').strip()}" in wanted
            )
        ]

    visual_files = {p.stem for p in vis_dir.glob("*.json")} if vis_dir.exists() else set()
    rows = []
    failures = []
    for p in raw_files:
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            failures.append({"case_id": p.stem, "error": f"raw json: {exc}"})
            continue
        attempts = raw.get("attempts") or []
        last = attempts[-1] if attempts else {}
        usage = last.get("usage") or {}
        rows.append({
            "case_id": p.stem,
            "visual_written": p.stem in visual_files,
            "latency_s": last.get("latency_s"),
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "total_tokens": usage.get("total_tokens"),
            "attempts": len(attempts),
            "model": raw.get("model"),
            "data_egress": raw.get("data_egress"),
        })
        if p.stem not in visual_files:
            failures.append({"case_id": p.stem, "error": last.get("error") or "no visual report"})

    lat = [r["latency_s"] for r in rows if isinstance(r["latency_s"], (int, float))]
    comp = [r["completion_tokens"] for r in rows if isinstance(r["completion_tokens"], (int, float))]
    prompt = [r["prompt_tokens"] for r in rows if isinstance(r["prompt_tokens"], (int, float))]
    summary = {
        "split": args.split,
        "n_raw_cases": len(raw_files),
        "n_visual_cases": sum(1 for r in rows if r["visual_written"]),
        "n_failures": len(failures),
        "failures_count": len(failures),
        "model_names": sorted({r["model"] for r in rows if r.get("model")}),
        "data_egress_modes": sorted({r["data_egress"] for r in rows if r.get("data_egress")}),
        "latency_s": {
            "total": round(sum(lat), 2) if lat else None,
            "mean": round(statistics.mean(lat), 2) if lat else None,
            "median": round(statistics.median(lat), 2) if lat else None,
            "min": min(lat) if lat else None,
            "max": max(lat) if lat else None,
            "n": len(lat),
        },
        "prompt_tokens": {
            "total": sum(prompt) if prompt else None,
            "mean": round(statistics.mean(prompt), 2) if prompt else None,
        },
        "completion_tokens": {
            "total": sum(comp) if comp else None,
            "mean": round(statistics.mean(comp), 2) if comp else None,
            "median": round(statistics.median(comp), 2) if comp else None,
        },
        "failures": failures,
        "rows": rows,
    }
    dump_json(out / "logs" / "inference_summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("rows", "failures")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
