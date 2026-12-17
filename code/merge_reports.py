#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Merge visual reports into the nonvisual JSON scaffolds.

Supports --split-file / --split filtering and optional --scaffold-dir so
per-run output directories can share a common scaffold directory.
"""
from __future__ import annotations

import argparse
import copy
import json
import pathlib
import sys
from datetime import datetime, timezone

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from common import dump_json, load_split_rows, parse_split_spec  # noqa: E402

VISUAL_KEYS = [
    "normal_observations", "lesions", "endoscopic_findings",
    "visual_impression", "not_assessable",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT))
    ap.add_argument("--scaffold-dir", default=None,
                    help="defaults to <out>/json_scaffold")
    ap.add_argument("--split-file", default=None)
    ap.add_argument("--split", default="all")
    ap.add_argument("--strict", action="store_true",
                    help="fail if any scaffold in the target split lacks a visual report")
    args = ap.parse_args()

    out = pathlib.Path(args.out).resolve()
    sc_dir = pathlib.Path(args.scaffold_dir).resolve() if args.scaffold_dir else (out / "json_scaffold")
    vis_dir = out / "visual_reports"
    final_dir = out / "final_reports"
    final_dir.mkdir(parents=True, exist_ok=True)

    wanted_splits = parse_split_spec(args.split)
    split_map = load_split_rows(pathlib.Path(args.split_file)) if args.split_file else None
    if wanted_splits is not None and split_map is None:
        raise SystemExit(f"--split {args.split!r} requires --split-file")

    sc_files = sorted(sc_dir.glob("*.json"))
    if split_map is not None and wanted_splits is not None:
        filtered = []
        for sp in sc_files:
            srow = split_map.get(sp.stem)
            if not srow:
                continue
            sp_val = (srow.get("split") or "").strip().lower()
            fold_val = f"fold_{(srow.get('fold') or '').strip()}"
            if sp_val in wanted_splits or fold_val in wanted_splits:
                filtered.append(sp)
        sc_files = filtered

    merged = skipped = failed = 0
    details = []
    for sp in sc_files:
        cid = sp.stem
        vp = vis_dir / f"{cid}.json"
        scaffold = json.loads(sp.read_text(encoding="utf-8"))
        if not vp.exists():
            skipped += 1
            details.append({"case_id": cid, "status": "skipped_missing_visual_report"})
            continue
        try:
            visual = json.loads(vp.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            failed += 1
            details.append({"case_id": cid, "status": "invalid_visual_json", "error": str(exc)})
            continue
        missing = [k for k in VISUAL_KEYS if k not in visual]
        if missing:
            failed += 1
            details.append({"case_id": cid, "status": "missing_visual_fields", "missing": missing})
            continue
        final = copy.deepcopy(scaffold)
        for k in VISUAL_KEYS:
            final["visual_report"][k] = visual[k]
        raw_path = out / "inference" / "raw_responses" / f"{cid}.json"
        raw_meta = {}
        if raw_path.exists():
            try:
                raw_meta = json.loads(raw_path.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                raw_meta = {}
        final["provenance"]["visual_generation"] = {
            "source": str(vp),
            "raw_response": str(raw_path) if raw_path.exists() else None,
            "model": raw_meta.get("model"),
            "provider": raw_meta.get("provider"),
            "base_url": raw_meta.get("base_url"),
            "data_egress": raw_meta.get("data_egress", "local_loopback_only"),
            "prompt_version": raw_meta.get("prompt_version") or final["provenance"].get("prompt_version"),
            "n_frames": raw_meta.get("n_frames"),
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "note": "model-generated visual fields; clinician review required",
        }
        final["provenance"]["prompt_version"] = raw_meta.get("prompt_version")
        notes = set(final["quality_control"].get("notes", []))
        notes.add("visual_fields_are_model_generated_not_clinician_confirmed")
        final["quality_control"]["notes"] = sorted(notes)
        dump_json(final_dir / f"{cid}.json", final)
        merged += 1
        details.append({"case_id": cid, "status": "merged"})

    summary = {
        "split": args.split,
        "n_scaffolds_in_scope": len(sc_files),
        "merged": merged,
        "skipped_missing_visual": skipped,
        "failed": failed,
        "strict": args.strict,
        "details": details,
    }
    dump_json(out / "logs" / "merge_summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "details"},
                     ensure_ascii=False, indent=2))
    if args.strict and (skipped or failed or len(sc_files) == 0):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
