#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Validate JSON scaffolds / visual reports / final reports against JSON Schema."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import jsonschema  # noqa: E402
from common import PACKAGE_ROOT, dump_json, load_split_rows, parse_split_spec  # noqa: E402


def filter_files(files: list[pathlib.Path], split_map: dict | None, wanted: set[str] | None) -> list[pathlib.Path]:
    if split_map is None or wanted is None:
        return files
    out = []
    for p in files:
        srow = split_map.get(p.stem)
        if not srow:
            continue
        sp_val = (srow.get("split") or "").strip().lower()
        fold_val = f"fold_{(srow.get('fold') or '').strip()}"
        if sp_val in wanted or fold_val in wanted:
            out.append(p)
    return out


def validate_dir(path: pathlib.Path, schema: dict, update: bool,
                 split_map: dict | None, wanted: set[str] | None) -> dict:
    validator = jsonschema.Draft202012Validator(schema)
    files = filter_files(sorted(path.glob("*.json")), split_map, wanted) if path.exists() else []
    errors = []
    visual_null = {
        "normal_observations": 0, "lesions": 0, "endoscopic_findings": 0,
        "visual_impression": 0, "not_assessable": 0,
    }
    valid = 0
    for p in files:
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            errors.append({"file": p.name, "error": f"json parse: {exc}"})
            continue
        errs = sorted(validator.iter_errors(obj), key=lambda e: list(e.path))
        if errs:
            for e in errs:
                errors.append({
                    "file": p.name,
                    "path": "/".join(str(x) for x in e.path),
                    "error": e.message,
                })
        else:
            valid += 1
            if "visual_report" in obj:
                for k in visual_null:
                    if obj["visual_report"].get(k) is None:
                        visual_null[k] += 1
                if update:
                    obj["quality_control"]["schema_valid"] = True
                    dump_json(p, obj)
    return {
        "n_files": len(files),
        "n_valid": valid,
        "n_invalid": len(files) - valid,
        "valid_rate": round(valid / len(files), 6) if files else None,
        "visual_null_counts": visual_null,
        "errors": errors[:200],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["scaffold", "visual", "final", "all"],
                    default="scaffold")
    ap.add_argument("--root", default=str(PACKAGE_ROOT),
                    help="run output root containing reports/")
    ap.add_argument("--scaffold-dir", default=None)
    ap.add_argument("--config-dir", default=str(PACKAGE_ROOT / "configs"))
    ap.add_argument("--split-file", default=None)
    ap.add_argument("--split", default="all")
    ap.add_argument("--update", action="store_true",
                    help="set quality_control.schema_valid=true for valid scaffolds/finals")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = pathlib.Path(args.root).resolve()
    cfg_dir = pathlib.Path(args.config_dir).resolve()
    sc_dir = pathlib.Path(args.scaffold_dir).resolve() if args.scaffold_dir else (root / "json_scaffold")
    out_path = pathlib.Path(args.out) if args.out else root / "evaluation" / "schema_validation.json"

    wanted = parse_split_spec(args.split)
    split_map = load_split_rows(pathlib.Path(args.split_file)) if args.split_file else None
    if wanted is not None and split_map is None:
        raise SystemExit(f"--split {args.split!r} requires --split-file")

    report = {"target": args.target, "split": args.split, "root": str(root), "results": {}}
    if args.target in ("scaffold", "final", "all"):
        schema = json.loads((cfg_dir / "report_schema.json").read_text(encoding="utf-8"))
        if args.target in ("scaffold", "all"):
            report["results"]["scaffold"] = validate_dir(sc_dir, schema, args.update, split_map, wanted)
        if args.target in ("final", "all"):
            report["results"]["final"] = validate_dir(
                root / "final_reports", schema, args.update, split_map, wanted
            )
    if args.target in ("visual", "all"):
        schema = json.loads((cfg_dir / "visual_output_schema.json").read_text(encoding="utf-8"))
        report["results"]["visual"] = validate_dir(
            root / "visual_reports", schema, False, split_map, wanted
        )

    report["jsonschema_version"] = getattr(jsonschema, "__version__", "unknown")
    dump_json(out_path, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if any(r["n_invalid"] for r in report["results"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
