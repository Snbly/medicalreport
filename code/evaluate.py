#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate generated visual reports against reference labels and report text.

Features in v2:
- Supports --split-file / --split so metrics are computed strictly on the target split (e.g. test or val).
- Defaults --predictions and --per-case relative to --out (preventing cross-run contamination).
- Computes non-parametric bootstrap 95% confidence intervals (--bootstrap 1000).
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import random
import statistics
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from jsonschema import Draft202012Validator  # noqa: E402

from common import (  # noqa: E402
    DEFAULT_DATA_ROOT, PACKAGE_ROOT, certainty_of, char_rouge_l,
    dump_json, filter_rows_by_split, lesion_type, load_cases, safe_mean,
)

PRIMARY = [
    ("polyp", "polyps"),
    ("hemorrhoid", "hemorrhoid"),
    ("diverticulum", "diverticulosis"),
    ("erosion", "erosion"),
    ("scar", "scar"),
]
EXPLORATORY = [
    ("ulcer", "ulcer"),
    ("inflammation", "colitis"),
]


def precision_recall(tp: int, fp: int, fn: int) -> tuple[float | None, float | None, float | None]:
    p = tp / (tp + fp) if (tp + fp) else None
    r = tp / (tp + fn) if (tp + fn) else None
    if p is not None and r is not None and p + r:
        f1 = 2 * p * r / (p + r)
    elif (tp + fn) > 0 and (tp + fp) == 0:
        f1 = 0.0
    else:
        f1 = None
    return (
        round(p, 6) if p is not None else None,
        round(r, 6) if r is not None else None,
        round(f1, 6) if f1 is not None else None,
    )


def quantile(sorted_vals: list[float], q: float) -> float | None:
    if not sorted_vals:
        return None
    idx = q * (len(sorted_vals) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return round(sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac, 6)


def compute_bootstrap_ci(eval_records: list[dict], n_boot: int, seed: int) -> dict:
    """Bootstrap 95% CIs across schema-valid evaluated cases."""
    if len(eval_records) < 2 or n_boot <= 0:
        return {"n_boot": 0, "n_eval_cases": len(eval_records)}
    rng = random.Random(seed)
    n = len(eval_records)
    macro_samples: list[float] = []
    micro_samples: list[float] = []
    class_samples: dict[str, list[float]] = {name: [] for name, _ in PRIMARY}
    rf_samples: list[float] = []
    ri_samples: list[float] = []

    for _ in range(n_boot):
        sample = [eval_records[rng.randrange(n)] for _ in range(n)]
        m_vals = []
        mtp = mfp = mfn = 0
        for name, _ in PRIMARY:
            tp = sum(1 for r in sample if r["pred"][name] and r["ref"][name])
            fp = sum(1 for r in sample if r["pred"][name] and not r["ref"][name])
            fn = sum(1 for r in sample if (not r["pred"][name]) and r["ref"][name])
            _, _, f1 = precision_recall(tp, fp, fn)
            if f1 is not None:
                class_samples[name].append(f1)
                m_vals.append(f1)
            mtp += tp
            mfp += fp
            mfn += fn
        if m_vals:
            macro_samples.append(sum(m_vals) / len(m_vals))
        _, _, mf1 = precision_recall(mtp, mfp, mfn)
        if mf1 is not None:
            micro_samples.append(mf1)
        rf_samples.append(sum(r["rouge_f"] for r in sample) / n)
        ri_samples.append(sum(r["rouge_i"] for r in sample) / n)

    def ci_pair(vals: list[float]) -> dict | None:
        if not vals:
            return None
        s = sorted(vals)
        return {"ci95_low": quantile(s, 0.025), "ci95_high": quantile(s, 0.975)}

    return {
        "n_boot": n_boot,
        "seed": seed,
        "n_eval_cases": n,
        "macro_f1": ci_pair(macro_samples),
        "micro_f1": ci_pair(micro_samples),
        "per_class_f1": {name: ci_pair(vals) for name, vals in class_samples.items()},
        "findings_rouge_l_f1": ci_pair(rf_samples),
        "impression_rouge_l_f1": ci_pair(ri_samples),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    ap.add_argument("--out", default=str(PACKAGE_ROOT))
    ap.add_argument("--config-dir", default=str(PACKAGE_ROOT / "configs"))
    ap.add_argument("--scaffold-dir", default=None)
    ap.add_argument("--predictions", default=None)
    ap.add_argument("--per-case", default=None)
    ap.add_argument("--split-file", default=None)
    ap.add_argument("--split", default="all")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261217)
    args = ap.parse_args()

    out = pathlib.Path(args.out).resolve()
    data_root = pathlib.Path(args.data_root).resolve()
    cfg_dir = pathlib.Path(args.config_dir).resolve()
    sc_dir = pathlib.Path(args.scaffold_dir).resolve() if args.scaffold_dir else (out / "json_scaffold")
    pred_dir = pathlib.Path(args.predictions).resolve() if args.predictions else (out / "visual_reports")
    eval_dir = out / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    per_case_path = pathlib.Path(args.per_case) if args.per_case else (eval_dir / "per_case_results.csv")

    all_rows = load_cases(data_root)
    rows, split_info = filter_rows_by_split(all_rows, args.split_file, args.split)
    target_ids = {r["case_id"] for r in rows}
    ref_by_id = {r["case_id"]: r for r in rows}

    scaffold_by_id = {}
    if sc_dir.exists():
        for p in sorted(sc_dir.glob("*.json")):
            if p.stem in target_ids:
                scaffold_by_id[p.stem] = json.loads(p.read_text(encoding="utf-8"))

    visual_schema = json.loads((cfg_dir / "visual_output_schema.json").read_text(encoding="utf-8"))
    validator = Draft202012Validator(visual_schema)
    visual_by_id = {}
    parse_errors = {}
    schema_errors = {}
    raw_by_id = {}
    raw_dir = out / "inference" / "raw_responses"
    if raw_dir.exists():
        for p in sorted(raw_dir.glob("*.json")):
            if p.stem not in target_ids:
                continue
            try:
                raw_by_id[p.stem] = json.loads(p.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                raw_by_id[p.stem] = {}
    if pred_dir.exists():
        for p in sorted(pred_dir.glob("*.json")):
            if p.stem not in target_ids:
                continue
            try:
                obj = json.loads(p.read_text(encoding="utf-8"))
                visual_by_id[p.stem] = obj
            except Exception as exc:  # noqa: BLE001
                parse_errors[p.stem] = str(exc)
    for cid, obj in visual_by_id.items():
        errs = sorted(validator.iter_errors(obj), key=lambda e: list(e.path))
        if errs:
            schema_errors[cid] = [e.message for e in errs[:20]]

    attempted = len(set(visual_by_id) | set(parse_errors) | set(raw_by_id))
    generated = len(visual_by_id)
    schema_valid = generated - len(schema_errors)
    failed = attempted - schema_valid
    not_run = len(rows) - attempted

    stats = {name: {"tp": 0, "fp": 0, "fn": 0, "support": 0, "evaluated": 0}
             for name, _ in PRIMARY + EXPLORATORY}
    any_stats = {name: {"tp": 0, "fp": 0, "fn": 0,
                        "possible_cases": 0, "possible_ref_positive": 0}
                 for name, _ in PRIMARY + EXPLORATORY}
    per_case = []
    rouge_f, rouge_i = [], []
    boot_records = []

    for row in rows:
        cid = row["case_id"]
        sc = scaffold_by_id.get(cid, {})
        raw = sc.get("provenance", {}).get("raw_text_fields", {})
        visual = visual_by_id.get(cid)
        inference_status = "not_run"
        json_valid = None
        schema_ok = None
        pred_primary = None
        pred_possible = None
        rouge_findings = None
        rouge_impression = None
        visual_impression = None
        pred_types = []
        possible_types = []
        notes = []

        if cid in parse_errors:
            inference_status = "parse_failed"
            json_valid = False
            schema_ok = False
            notes.append(parse_errors[cid])
        elif visual is None and cid in raw_by_id:
            final_parsed = raw_by_id[cid].get("final_parsed")
            json_valid = isinstance(final_parsed, dict)
            schema_ok = False
            inference_status = "schema_failed" if json_valid else "parse_failed"
            notes.append("raw response exists but no valid visual report was written")
        elif visual is not None:
            inference_status = "ok" if cid not in schema_errors else "schema_failed"
            json_valid = True
            schema_ok = cid not in schema_errors
            if schema_errors.get(cid):
                notes.extend(schema_errors[cid][:3])
            lesions = visual.get("lesions")
            if schema_ok and isinstance(lesions, list):
                pred_primary = set()
                pred_possible = set()
                for lesion in lesions:
                    t = lesion_type(lesion.get("type"))
                    cert = certainty_of(lesion)
                    pred_types.append(t)
                    if cert == "definite":
                        pred_primary.add(t)
                    else:
                        pred_possible.add(t)
                possible_types = sorted(pred_possible)
                visual_impression = visual.get("visual_impression")
                rouge_findings = char_rouge_l(raw.get("findings", ""),
                                              visual.get("endoscopic_findings", ""))
                rouge_impression = char_rouge_l(raw.get("diagnosis", ""),
                                                visual.get("visual_impression", ""))
                rouge_f.append(rouge_findings["f1"])
                rouge_i.append(rouge_impression["f1"])
            else:
                notes.append("visual lesions missing/null or schema failed; not treated as negative")

        ref = {name: str(ref_by_id[cid].get(col)).lower() == "true" for name, col in PRIMARY}
        if schema_ok and pred_primary is not None:
            boot_records.append({
                "case_id": cid,
                "ref": ref,
                "pred": {name: (name in pred_primary) for name, _ in PRIMARY},
                "rouge_f": rouge_findings["f1"] if rouge_findings else 0.0,
                "rouge_i": rouge_impression["f1"] if rouge_impression else 0.0,
            })

        for name, col in PRIMARY + EXPLORATORY:
            ref_pos = str(ref_by_id[cid].get(col)).lower() == "true"
            stats[name]["support"] += int(ref_pos)
            if schema_ok and pred_primary is not None:
                pred_pos = name in pred_primary
                stats[name]["evaluated"] += 1
                if pred_pos and ref_pos:
                    stats[name]["tp"] += 1
                elif pred_pos and not ref_pos:
                    stats[name]["fp"] += 1
                elif (not pred_pos) and ref_pos:
                    stats[name]["fn"] += 1

                pred_any = name in pred_primary or (pred_possible is not None and name in pred_possible)
                if pred_any and ref_pos:
                    any_stats[name]["tp"] += 1
                elif pred_any and not ref_pos:
                    any_stats[name]["fp"] += 1
                elif (not pred_any) and ref_pos:
                    any_stats[name]["fn"] += 1
                if pred_possible is not None and name in pred_possible and name not in pred_primary:
                    any_stats[name]["possible_cases"] += 1
                    if ref_pos:
                        any_stats[name]["possible_ref_positive"] += 1

        ref_row = {f"ref_{name}": ref_by_id[cid].get(col) for name, col in PRIMARY}
        pred_row = {
            f"pred_{name}": (name in pred_primary) if pred_primary is not None else None
            for name, _ in PRIMARY
        }
        all_match = None
        if pred_primary is not None:
            all_match = all((name in pred_primary) == ref[name] for name, _ in PRIMARY)

        per_case.append({
            "case_id": cid,
            "inference_status": inference_status,
            "json_valid": json_valid,
            "schema_valid": schema_ok,
            **ref_row,
            **pred_row,
            "predicted_lesion_types": ";".join(sorted(set(pred_types))),
            "predicted_possible_types": ";".join(sorted(set(possible_types or []))),
            "all_primary_classes_match": all_match,
            "original_diagnosis": str(raw.get("diagnosis", "")).replace("\n", " | "),
            "visual_impression": (str(visual_impression).replace("\n", " | ")
                                  if visual_impression is not None else None),
            "rouge_l_findings_f1": rouge_findings["f1"] if rouge_findings else None,
            "rouge_l_impression_f1": rouge_impression["f1"] if rouge_impression else None,
            "notes": " | ".join(notes),
        })

    per_class_rows = []
    macro_values = []
    micro_tp = micro_fp = micro_fn = 0
    for name, _ in PRIMARY + EXPLORATORY:
        s = stats[name]
        p, r, f1 = precision_recall(s["tp"], s["fp"], s["fn"])
        role = "primary" if name in {x[0] for x in PRIMARY} else "exploratory"
        per_class_rows.append({
            "class": name, "role": role, "support": s["support"],
            "evaluated_cases": s["evaluated"],
            "tp": s["tp"], "fp": s["fp"], "fn": s["fn"],
            "precision": p, "recall": r, "f1": f1,
        })
        if role == "primary":
            if f1 is not None:
                macro_values.append(f1)
            micro_tp += s["tp"]
            micro_fp += s["fp"]
            micro_fn += s["fn"]
    macro_f1 = round(sum(macro_values) / len(macro_values), 6) if macro_values else None
    micro_p, micro_r, micro_f1 = precision_recall(micro_tp, micro_fp, micro_fn)

    possible_rows = []
    for name, _ in PRIMARY + EXPLORATORY:
        s = any_stats[name]
        p, r, f1 = precision_recall(s["tp"], s["fp"], s["fn"])
        possible_rows.append({
            "class": name,
            "role": "primary" if name in {x[0] for x in PRIMARY} else "exploratory",
            "possible_cases": s["possible_cases"],
            "possible_ref_positive": s["possible_ref_positive"],
            "any_mention_tp": s["tp"],
            "any_mention_fp": s["fp"],
            "any_mention_fn": s["fn"],
            "any_mention_precision": p,
            "any_mention_recall": r,
            "any_mention_f1": f1,
            "note": "secondary analysis; mixes definite + possible/probable",
        })

    per_case_path.parent.mkdir(parents=True, exist_ok=True)
    if per_case:
        with per_case_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(per_case[0].keys()))
            w.writeheader()
            w.writerows(per_case)
    with (eval_dir / "per_class_metrics.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_class_rows[0].keys()))
        w.writeheader()
        w.writerows(per_class_rows)
    with (eval_dir / "possible_detections.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(possible_rows[0].keys()))
        w.writeheader()
        w.writerows(possible_rows)
    text_rows = [{
        "case_id": x["case_id"],
        "rouge_l_findings_f1": x["rouge_l_findings_f1"],
        "rouge_l_impression_f1": x["rouge_l_impression_f1"],
        "inference_status": x["inference_status"],
    } for x in per_case]
    if text_rows:
        with (eval_dir / "text_similarity.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(text_rows[0].keys()))
            w.writeheader()
            w.writerows(text_rows)

    boot_ci = compute_bootstrap_ci(boot_records, args.bootstrap, args.seed)
    status = "not_run" if attempted == 0 else ("ok" if failed == 0 and not_run == 0 else "partial")
    metrics = {
        "status": status,
        "split": split_info,
        "n_cases_total": len(rows),
        "n_attempted": attempted,
        "n_generated": generated,
        "n_json_parsed": generated,
        "n_schema_valid": schema_valid,
        "n_failed": failed,
        "n_not_run": not_run,
        "json_legality_rate": round(schema_valid / attempted, 6) if attempted else None,
        "lesion_primary": {
            "classes": {r["class"]: r for r in per_class_rows if r["role"] == "primary"},
            "macro_f1": macro_f1,
            "micro_f1": micro_f1,
            "micro_precision": micro_p,
            "micro_recall": micro_r,
            "micro_tp": micro_tp,
            "micro_fp": micro_fp,
            "micro_fn": micro_fn,
        },
        "exploratory": {r["class"]: r for r in per_class_rows if r["role"] == "exploratory"},
        "possible_detections": {r["class"]: r for r in possible_rows},
        "text_similarity": {
            "findings_rouge_l_f1": {
                "mean": safe_mean(rouge_f),
                "median": round(statistics.median(rouge_f), 6) if rouge_f else None,
                "n": len(rouge_f),
            },
            "impression_rouge_l_f1": {
                "mean": safe_mean(rouge_i),
                "median": round(statistics.median(rouge_i), 6) if rouge_i else None,
                "n": len(rouge_i),
            },
        },
        "bootstrap_95ci": boot_ci,
    }
    dump_json(eval_dir / "metrics_summary.json", metrics)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
