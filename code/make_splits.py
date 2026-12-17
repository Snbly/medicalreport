#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Multi-label iterative stratification for colonoscopy cases (train / val / test + K-fold).

Outputs:
- splits/split_v1.csv        (gitignored; contains case_id -> split, fold)
- splits/split_v1.meta.json  (safe for public repo; aggregate counts & SHA-256 only)
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import pathlib
import random
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from common import (  # noqa: E402
    DEFAULT_DATA_ROOT, EXPLORATORY_LABELS, LESION_LABELS, PACKAGE_ROOT,
    dump_json, file_sha256, load_cases, load_frames,
)

LABEL_COLS = list(LESION_LABELS.values()) + list(EXPLORATORY_LABELS.values())


def is_pos(row: dict, col: str) -> bool:
    return str(row.get(col, "")).strip().lower() == "true"


def iterative_stratify(
    groups: list[dict],
    ratios: list[float],
    n_labels: int,
    seed: int,
) -> list[int]:
    """Assign each group in `groups` to bucket index 0..len(ratios)-1."""
    rng = random.Random(seed)
    n_buckets = len(ratios)
    total_weight = sum(g["size"] for g in groups)
    desired_size = [total_weight * r for r in ratios]

    label_totals = [0] * n_labels
    for g in groups:
        for l_idx, val in enumerate(g["labels"]):
            if val:
                label_totals[l_idx] += g["size"]
    desired_label = [
        [label_totals[l_idx] * r for l_idx in range(n_labels)]
        for r in ratios
    ]

    assigned = [-1] * len(groups)
    unassigned = set(range(len(groups)))

    while unassigned:
        # Find positive label with fewest remaining unassigned groups (>0)
        label_candidates = []
        for l_idx in range(n_labels):
            rem = [gi for gi in unassigned if groups[gi]["labels"][l_idx] > 0]
            if rem:
                label_candidates.append((len(rem), rng.random(), l_idx, rem))

        if not label_candidates:
            # Remaining groups have all-zero labels (if any); assign by remaining bucket capacity
            rem_list = list(unassigned)
            rng.shuffle(rem_list)
            for gi in rem_list:
                best_b = max(
                    range(n_buckets),
                    key=lambda b: (round(desired_size[b], 6), rng.random()),
                )
                assigned[gi] = best_b
                desired_size[best_b] -= groups[gi]["size"]
                unassigned.remove(gi)
            break

        label_candidates.sort(key=lambda x: (x[0], x[1]))
        _, _, chosen_l, rem_groups = label_candidates[0]
        rng.shuffle(rem_groups)
        # Assign larger multi-case groups first
        rem_groups.sort(key=lambda gi: (-groups[gi]["size"], rng.random()))

        for gi in rem_groups:
            if gi not in unassigned:
                continue
            best_b = max(
                range(n_buckets),
                key=lambda b: (
                    round(desired_label[b][chosen_l], 6),
                    round(desired_size[b], 6),
                    rng.random(),
                ),
            )
            assigned[gi] = best_b
            unassigned.remove(gi)
            desired_size[best_b] -= groups[gi]["size"]
            for l_idx, val in enumerate(groups[gi]["labels"]):
                if val:
                    desired_label[best_b][l_idx] -= groups[gi]["size"]

    return assigned


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    ap.add_argument("--out-dir", default=str(PACKAGE_ROOT / "splits"))
    ap.add_argument("--name", default="split_v1")
    ap.add_argument("--group-col", default="patient_id",
                    help="column to group multiple exams of same patient (falls back to case_id)")
    ap.add_argument("--train-ratio", type=float, default=0.60)
    ap.add_argument("--val-ratio", type=float, default=0.15)
    ap.add_argument("--test-ratio", type=float, default=0.25)
    ap.add_argument("--k-folds", type=int, default=5,
                    help="also assign k-fold CV index across all cases")
    ap.add_argument("--seed", type=int, default=20261217)
    args = ap.parse_args()

    ratio_sum = args.train_ratio + args.val_ratio + args.test_ratio
    if abs(ratio_sum - 1.0) > 1e-5:
        raise SystemExit(f"train + val + test ratios must sum to 1.0, got {ratio_sum}")

    data_root = pathlib.Path(args.data_root).resolve()
    out_dir = pathlib.Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_cases(data_root)
    if not rows:
        raise SystemExit("cases.csv is empty")
    frames_by_case = load_frames(data_root)

    # Group by patient_id if column exists and is non-empty, else case_id
    grouped: dict[str, list[dict]] = {}
    has_group_col = any((r.get(args.group_col) or "").strip() for r in rows)
    for r in rows:
        gid = (r.get(args.group_col) or "").strip() if has_group_col else ""
        if not gid:
            gid = r["case_id"]
        grouped.setdefault(gid, []).append(r)

    group_list = []
    for gid in sorted(grouped):
        g_rows = grouped[gid]
        vec = [int(any(is_pos(r, col) for r in g_rows)) for col in LABEL_COLS]
        no_lesion = int(sum(vec) == 0)
        vec.append(no_lesion)
        group_list.append({
            "group_id": gid,
            "rows": g_rows,
            "size": len(g_rows),
            "labels": vec,
        })

    split_names = ["train", "val", "test"]
    ratios = [args.train_ratio, args.val_ratio, args.test_ratio]
    bucket_idx = iterative_stratify(group_list, ratios, len(LABEL_COLS) + 1, args.seed)

    fold_ratios = [1.0 / args.k_folds] * args.k_folds
    fold_idx = iterative_stratify(group_list, fold_ratios, len(LABEL_COLS) + 1, args.seed + 99)

    csv_rows = []
    for g, b_i, f_i in zip(group_list, bucket_idx, fold_idx):
        sp = split_names[b_i]
        for r in g["rows"]:
            cid = r["case_id"]
            any_l = any(is_pos(r, col) for col in LABEL_COLS)
            csv_rows.append({
                "case_id": cid,
                "group_id": g["group_id"],
                "split": sp,
                "fold": f_i,
                "n_frames": len(frames_by_case.get(cid, [])),
                "any_lesion": any_l,
                "_raw": r,
            })

    csv_rows.sort(key=lambda x: x["case_id"])
    csv_path = out_dir / f"{args.name}.csv"
    fieldnames = ["case_id", "group_id", "split", "fold", "n_frames", "any_lesion"]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for cr in csv_rows:
            w.writerow({k: cr[k] for k in fieldnames})

    sha = file_sha256(csv_path)

    # Aggregate statistics ONLY (safe for public GitHub repo; zero case_ids!)
    per_split_stats = {}
    warnings = []
    for sp in split_names + ["all"]:
        sub = csv_rows if sp == "all" else [x for x in csv_rows if x["split"] == sp]
        label_dist = {
            col: sum(1 for x in sub if is_pos(x["_raw"], col))
            for col in LABEL_COLS
        }
        label_dist["no_lesion"] = sum(1 for x in sub if not x["any_lesion"])
        per_split_stats[sp] = {
            "n_cases": len(sub),
            "n_groups": len({x["group_id"] for x in sub}),
            "n_frames": sum(x["n_frames"] for x in sub),
            "n_any_lesion": sum(1 for x in sub if x["any_lesion"]),
            "label_positives": label_dist,
        }

    for primary_name, col in LESION_LABELS.items():
        test_pos = per_split_stats["test"]["label_positives"][col]
        train_pos = per_split_stats["train"]["label_positives"][col]
        if test_pos < 2:
            warnings.append(
                f"Primary class {primary_name!r} ({col}) has only {test_pos} positive case(s) in test; "
                "rely on macro/micro F1 + bootstrap CI or 5-fold CV rather than single-class F1."
            )
        if train_pos < 1:
            warnings.append(
                f"Primary class {primary_name!r} ({col}) has 0 positive cases in train!"
            )

    # Verify strict group disjointness across train / val / test
    g_train = {x["group_id"] for x in csv_rows if x["split"] == "train"}
    g_val = {x["group_id"] for x in csv_rows if x["split"] == "val"}
    g_test = {x["group_id"] for x in csv_rows if x["split"] == "test"}
    assert not (g_train & g_val) and not (g_train & g_test) and not (g_val & g_test), "group leak!"

    meta = {
        "name": args.name,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "method": "multi_label_iterative_stratification_v1",
        "seed": args.seed,
        "group_column_used": args.group_col if has_group_col else "case_id",
        "multi_case_groups_detected": len(rows) - len(group_list),
        "target_ratios": {
            "train": args.train_ratio,
            "val": args.val_ratio,
            "test": args.test_ratio,
        },
        "k_folds": args.k_folds,
        "split_csv_filename": csv_path.name,
        "split_csv_sha256": sha,
        "group_disjoint_verified": True,
        "splits": per_split_stats,
        "fold_case_counts": {
            f"fold_{i}": sum(1 for x in csv_rows if x["fold"] == i)
            for i in range(args.k_folds)
        },
        "warnings": warnings,
        "public_repo_safe": True,
    }
    meta_path = out_dir / f"{args.name}.meta.json"
    dump_json(meta_path, meta)
    print(json.dumps(meta, ensure_ascii=False, indent=2) if "json" in globals() else "")
    print(f"wrote {csv_path} (sha256={sha[:16]}...)")
    print(f"wrote {meta_path}")


if __name__ == "__main__":
    import json
    main()
