#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Inspect a dataset directory or .zip archive and emit a public-repo-safe summary.

Designed for P0 server reconnaissance (e.g. /root/workspace/202609.zip).
Never prints patient names, case IDs, report text, or image content.
"""
from __future__ import annotations

import argparse
import collections
import csv
import io
import json
import pathlib
import zipfile

LABEL_COLS = [
    "polyps", "hemorrhoid", "diverticulosis", "erosion", "scar", "ulcer", "colitis"
]


def inspect_dir(root: pathlib.Path) -> dict:
    txts = list((root / "cases").glob("*.txt")) if (root / "cases").exists() else []
    imgs = [p for p in (root / "frames").iterdir() if p.is_file()] if (root / "frames").exists() else []
    ext_counts = collections.Counter(p.suffix.lower() for p in imgs)

    cases_csv = root / "labels" / "cases.csv"
    fidx_csv = root / "labels" / "frame_index.csv"
    rows = []
    cols = []
    if cases_csv.exists():
        with cases_csv.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            cols = list(reader.fieldnames or [])
            rows = list(reader)

    fidx_rows = 0
    fidx_cols = []
    if fidx_csv.exists():
        with fidx_csv.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            fidx_cols = list(reader.fieldnames or [])
            fidx_rows = sum(1 for _ in reader)

    return summarize_table(
        source=str(root),
        source_type="directory",
        top_entries=sorted(p.name for p in root.iterdir())[:20],
        n_txt=len(txts),
        n_img=len(imgs),
        img_exts=dict(ext_counts),
        cases_cols=cols,
        rows=rows,
        fidx_cols=fidx_cols,
        fidx_rows=fidx_rows,
    )


def inspect_zip(zpath: pathlib.Path) -> dict:
    with zipfile.ZipFile(zpath, "r") as zf:
        names = [i.filename for i in zf.infolist() if not i.is_dir()]
        top_dirs = sorted({n.split("/")[0] for n in names})[:20]
        txts = [n for n in names if "/cases/" in f"/{n}" and n.lower().endswith(".txt")]
        imgs = [n for n in names if "/frames/" in f"/{n}" or n.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))]
        ext_counts = collections.Counter(pathlib.Path(n).suffix.lower() for n in imgs)

        cases_entry = next((n for n in names if n.endswith("labels/cases.csv") or n.endswith("cases.csv")), None)
        fidx_entry = next((n for n in names if n.endswith("labels/frame_index.csv") or n.endswith("frame_index.csv")), None)
        other_csvs = [pathlib.Path(n).name for n in names if n.lower().endswith((".csv", ".xlsx", ".xls", ".json"))][:25]

        rows = []
        cols = []
        if cases_entry:
            raw = zf.read(cases_entry).decode("utf-8-sig", errors="replace")
            reader = csv.DictReader(io.StringIO(raw))
            cols = list(reader.fieldnames or [])
            rows = list(reader)

        fidx_rows = 0
        fidx_cols = []
        if fidx_entry:
            raw = zf.read(fidx_entry).decode("utf-8-sig", errors="replace")
            reader = csv.DictReader(io.StringIO(raw))
            fidx_cols = list(reader.fieldnames or [])
            fidx_rows = sum(1 for _ in reader)

        res = summarize_table(
            source=str(zpath),
            source_type="zip_archive",
            top_entries=top_dirs,
            n_txt=len(txts),
            n_img=len(imgs),
            img_exts=dict(ext_counts),
            cases_cols=cols,
            rows=rows,
            fidx_cols=fidx_cols,
            fidx_rows=fidx_rows,
        )
        res["total_zip_files"] = len(names)
        res["tabular_or_meta_filenames"] = other_csvs
        res["pipeline_ready_layout"] = bool(cases_entry and fidx_entry and txts and imgs)
        return res


def summarize_table(
    source: str,
    source_type: str,
    top_entries: list[str],
    n_txt: int,
    n_img: int,
    img_exts: dict,
    cases_cols: list[str],
    rows: list[dict],
    fidx_cols: list[str],
    fidx_rows: int,
) -> dict:
    label_pos = {}
    no_lesion = 0
    if rows:
        for col in LABEL_COLS:
            if col in cases_cols:
                label_pos[col] = sum(1 for r in rows if str(r.get(col, "")).strip().lower() == "true")
        if label_pos:
            no_lesion = sum(
                1 for r in rows
                if not any(str(r.get(c, "")).strip().lower() == "true" for c in label_pos)
            )

    candidate_id_cols = [c for c in cases_cols if "patient" in c.lower() or "pid" in c.lower()]
    unique_patient_counts = {
        c: len({(r.get(c) or "").strip() for r in rows if (r.get(c) or "").strip()})
        for c in candidate_id_cols
    }

    return {
        "source": source,
        "source_type": source_type,
        "top_level_entries_count": len(top_entries),
        "has_cases_csv": bool(cases_cols),
        "cases_csv_columns": cases_cols,
        "n_cases_csv_rows": len(rows),
        "n_txt_reports": n_txt,
        "has_frame_index_csv": bool(fidx_cols),
        "frame_index_columns": fidx_cols,
        "n_frame_index_rows": fidx_rows,
        "n_image_files": n_img,
        "image_extensions": img_exts,
        "label_positives": label_pos,
        "no_lesion_cases": no_lesion if rows else None,
        "patient_id_columns_unique_counts": unique_patient_counts,
        "public_repo_safe": True,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", required=True, help="dataset directory or .zip archive")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    p = pathlib.Path(args.path).resolve()
    if not p.exists():
        raise SystemExit(f"path not found: {p}")
    if p.is_file() and p.suffix.lower() == ".zip":
        info = inspect_zip(p)
    elif p.is_dir():
        info = inspect_dir(p)
    else:
        raise SystemExit(f"unsupported path: {p}")

    if args.out_json:
        out_p = pathlib.Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
