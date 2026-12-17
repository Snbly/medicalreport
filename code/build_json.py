#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build unified JSON scaffolds from the de-identified TXT/CSV dataset.

Supports variable dataset sizes and optional --split-file / --split filtering.
Visual fields are deliberately left null; no model is called.
"""
from __future__ import annotations

import argparse
import collections
import csv
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from common import (  # noqa: E402
    DEFAULT_DATA_ROOT, LESION_LABELS, PACKAGE_ROOT, SCALAR_KEYS, SCHEMA_VERSION,
    approval_blockers, dump_json, filter_rows_by_split, load_approval,
    load_cases, load_frames, parse_biopsy_sites, parse_bool, parse_boston,
    parse_float, parse_int, parse_report, prep_description, read_text,
    resolve_frame_path, split_pipe,
)


def any_lesion(row: dict) -> bool:
    cols = list(LESION_LABELS.values()) + ["ulcer", "colitis"]
    return any(str(row.get(k, "")).strip().lower() == "true" for k in cols)


def text_value(fields: dict, key: str) -> str | None:
    v = fields.get(key)
    return v if v not in (None, "") else None


def build_case(row: dict, frames: list[dict], data_root: pathlib.Path,
               approval: dict) -> tuple[dict, dict]:
    cid = row["case_id"]
    txt_path = data_root / "cases" / f"{cid}.txt"
    text = read_text(txt_path)
    fields, blocks = parse_report(text)
    findings = blocks.get("镜下所见", "")
    diagnosis = blocks.get("镜下诊断", "")
    clinical = blocks.get("临床诊断", "")
    recommendation = blocks.get("建议", "")
    biopsy_block = blocks.get("活检部位", "")

    text_components, text_total = parse_boston(findings)
    csv_total = parse_int(row.get("boston_total"))
    csv_components = [parse_int(row.get(k)) for k in
                      ("boston_right", "boston_transverse", "boston_left")]
    boston_consistent = None
    if None not in csv_components and csv_total is not None and text_total is not None and text_components:
        boston_consistent = (
            text_total == sum(text_components)
            and csv_total == text_total
            and csv_components == text_components
        )

    conflicts: list[dict] = []
    missing: list[str] = []
    flags: list[str] = []
    notes: list[str] = []

    for json_key, text_key, csv_key in (
        ("sex", "性别", "sex"),
        ("age", "年龄", "age"),
        ("patient_source", "病人来源", "patient_source"),
        ("exam_type", "检查类别", "exam_type"),
    ):
        tv = fields.get(text_key)
        cv = row.get(csv_key)
        if tv not in (None, "") and cv not in (None, "") and str(tv).strip() != str(cv).strip():
            conflicts.append({
                "type": "txt_csv_mismatch",
                "severity": "warning",
                "details": {"field": json_key, "txt": tv, "csv": cv},
            })

    if boston_consistent is False:
        conflicts.append({
            "type": "boston_score_inconsistent",
            "severity": "warning",
            "details": {
                "txt_total": text_total,
                "txt_components": text_components,
                "csv_total": csv_total,
                "csv_components": csv_components,
                "note": "Use the original field values; do not silently choose one.",
            },
        })
    if boston_consistent is None:
        missing.append("bowel_preparation.boston_text_score")

    cecal = parse_bool(row.get("cecal_intubation"))
    if fields.get("到达回盲部") is None:
        if cecal is False:
            cecal = None
        missing.append("procedure_info.cecal_intubation")
        flags.append("cecal_intubation_missing_not_negative")
    else:
        tv = parse_bool(fields.get("到达回盲部"))
        if tv is not None and cecal is not None and tv != cecal:
            conflicts.append({
                "type": "txt_csv_mismatch", "severity": "warning",
                "details": {"field": "cecal_intubation", "txt": tv, "csv": cecal},
            })

    complete = parse_bool(row.get("procedure_complete"))
    if complete is None:
        missing.append("procedure_info.procedure_complete")
    withdrawal = row.get("withdrawal_bucket") or None
    if withdrawal is None:
        missing.append("procedure_info.withdrawal_bucket")

    terminal = parse_bool(row.get("terminal_ileum_reached"))
    if terminal is False:
        flags.append("terminal_ileum_reached_false_is_text_absence_not_verified_negative")

    if row.get("positive") == "否" and any_lesion(row):
        flags.append("positive_field_all_no_but_lesion_present")

    if str(row.get("colitis")).lower() == "true" and ("回肠炎" in row.get("diagnosis_tags", "")):
        flags.append("colitis_label_includes_terminal_ileitis")
    if "？" in row.get("diagnosis_tags", "") or "?" in row.get("diagnosis_tags", ""):
        flags.append("diagnosis_contains_uncertainty")
    if str(row.get("ulcer")).lower() == "true":
        flags.append("ulcer_label_exploratory_possible_uncertain")

    pathology_sent = parse_bool(row.get("pathology_sent"))
    pathology_urgent = text_value(fields, "送病理")
    if pathology_sent and not pathology_urgent:
        missing.append("clinical_procedures.pathology_urgent")
    if pathology_sent:
        notes.append("pathology_result_unavailable_in_source")

    if parse_bool(row.get("biopsy")) and not biopsy_block:
        missing.append("clinical_procedures.biopsy_sites")
    if row.get("boston_total") in (None, ""):
        missing.append("bowel_preparation.boston_total")

    notes.append("clinical_diagnosis_is_nonvisual_and_must_not_enter_visual_inference")

    lesion_labels = {name: str(row.get(col)).lower() == "true"
                     for name, col in LESION_LABELS.items()}
    lesion_labels["ulcer_exploratory"] = str(row.get("ulcer")).lower() == "true"
    lesion_labels["colitis_exploratory"] = str(row.get("colitis")).lower() == "true"

    case_info = {
        "sex": row.get("sex") or text_value(fields, "性别"),
        "age": parse_int(row.get("age")) if row.get("age") not in (None, "") else parse_int(fields.get("年龄")),
        "exam_year": parse_int(row.get("exam_year")),
        "patient_source": row.get("patient_source") or text_value(fields, "病人来源"),
        "clinical_diagnosis": clinical or None,
    }
    procedure_info = {
        "exam_type": row.get("exam_type") or text_value(fields, "检查类别"),
        "exam_item": text_value(fields, "检查项目"),
        "observation_scope": text_value(fields, "观察范围"),
        "endoscope_type": text_value(fields, "内窥镜类型"),
        "report_title": text_value(fields, "报告标题"),
        "cecal_intubation": cecal,
        "terminal_ileum_reached": terminal,
        "procedure_complete": complete,
        "withdrawal_bucket": withdrawal,
        "withdrawal_time": text_value(fields, "TJSCEx"),
        "insertion_time": text_value(fields, "JJSC"),
        "total_time": text_value(fields, "JCSC"),
        "video_recorded": text_value(fields, "是否录像"),
        "video_duration_s": parse_float(row.get("video_duration_s")),
        "frames_n": parse_int(row.get("frames_n")) if row.get("frames_n") not in (None, "") else len(frames),
    }
    bowel = {
        "boston_total": csv_total,
        "boston_right": csv_components[0],
        "boston_transverse": csv_components[1],
        "boston_left": csv_components[2],
        "boston_text_total": text_total,
        "boston_text_components": text_components,
        "prep_description": prep_description(findings) or None,
        "score_consistent": boston_consistent,
    }
    clinical_procedures = {
        "biopsy": parse_bool(row.get("biopsy")),
        "biopsy_sites": parse_biopsy_sites(biopsy_block),
        "biopsy_site_count": parse_int(row.get("biopsy_site_count")),
        "biopsy_specimens": parse_int(row.get("biopsy_specimens")),
        "pathology_sent": pathology_sent,
        "pathology_urgent": pathology_urgent,
        "pathology_result": None,
        "pathology_concordance_raw": text_value(fields, "病理符合"),
        "resection": parse_bool(row.get("resection")),
        "resection_methods": split_pipe(row.get("resection_methods")),
        "clip_applied": parse_bool(row.get("clip_applied")),
        "treatment_item": text_value(fields, "治疗项目"),
    }
    administrative = {
        "report_physician": text_value(fields, "报告医师"),
        "report_physician_2": text_value(fields, "报告医师2"),
        "assistant": text_value(fields, "助手"),
        "applicant": text_value(fields, "申请医师"),
        "department": text_value(fields, "送检科室"),
        "charge": parse_int(row.get("charge")) if row.get("charge") not in (None, "") else parse_int(fields.get("收费额")),
        "positive": text_value(fields, "阳性"),
        "is_structured": text_value(fields, "IsStructured"),
        "printed": text_value(fields, "已打印"),
        "word_bank": text_value(fields, "词库种类"),
        "ca_type": text_value(fields, "CAType"),
        "send_type": text_value(fields, "送诊类型"),
        "detected_early_cancer": text_value(fields, "检出早癌"),
        "detected_adenoma": text_value(fields, "检出腺瘤"),
        "hp_judgement": text_value(fields, "Hp判断"),
        "dhpt_reason": text_value(fields, "DHPTReason"),
    }
    provenance = {
        "source_dataset": str(data_root),
        "source_txt": f"cases/{cid}.txt",
        "source_csv": "labels/cases.csv",
        "source_frame_index": "labels/frame_index.csv",
        "field_sources": {
            "case_info.sex": "labels/cases.csv:sex",
            "case_info.age": "labels/cases.csv:age",
            "case_info.exam_year": "labels/cases.csv:exam_year",
            "case_info.patient_source": "labels/cases.csv:patient_source",
            "case_info.clinical_diagnosis": f"cases/{cid}.txt:临床诊断",
            "procedure_info.exam_type": "labels/cases.csv:exam_type",
            "procedure_info.observation_scope": f"cases/{cid}.txt:观察范围",
            "bowel_preparation.boston_total": "labels/cases.csv:boston_total",
            "provenance.raw_text_fields.findings": f"cases/{cid}.txt:镜下所见",
            "provenance.raw_text_fields.diagnosis": f"cases/{cid}.txt:镜下诊断",
        },
        "raw_fields": fields,
        "raw_text_fields": {
            "findings": findings,
            "diagnosis": diagnosis,
            "clinical_diagnosis": clinical,
            "recommendation": recommendation,
            "biopsy_sites": biopsy_block,
        },
        "visual_generation": None,
        "prompt_version": None,
    }
    blockers = approval_blockers(approval)
    ethics_reason = (
        "Local-only vLLM inference permitted without external data egress; "
        "remote API export remains blocked unless approval fields are completed."
        if blockers else "approval recorded"
    )
    quality_control = {
        "schema_valid": None,
        "conflicts": conflicts,
        "missing_fields": sorted(set(missing)),
        "label_flags": sorted(set(flags)),
        "notes": sorted(set(notes)),
        "ethics_gate": {
            "ethics_approval_id": approval.get("ethics_approval_id") or None,
            "data_security_approval_id": approval.get("data_security_approval_id") or None,
            "no_export_commitment": approval.get("no_export_commitment") or "local_loopback_only",
            "inference_allowed": True,
            "reason": ethics_reason,
        },
    }
    obj = {
        "schema_version": SCHEMA_VERSION,
        "case_id": cid,
        "case_info": case_info,
        "procedure_info": procedure_info,
        "bowel_preparation": bowel,
        "visual_report": {
            "normal_observations": None,
            "lesions": None,
            "endoscopic_findings": None,
            "visual_impression": None,
            "not_assessable": None,
        },
        "clinical_procedures": clinical_procedures,
        "administrative_info": administrative,
        "provenance": provenance,
        "quality_control": quality_control,
    }
    audit = {
        "case_id": cid,
        "frames_indexed": len(frames),
        "frames_n_csv": parse_int(row.get("frames_n")),
        "any_lesion": any_lesion(row),
        "lesion_labels": lesion_labels,
        "diagnosis_tags": row.get("diagnosis_tags"),
        "boston_consistent": boston_consistent,
        "conflicts": conflicts,
        "missing_fields": sorted(set(missing)),
        "label_flags": sorted(set(flags)),
        "input_frames": [f["frame_id"] for f in frames],
    }
    return obj, audit


def build_data_audit(data_root: pathlib.Path, rows: list[dict], frames_by_case: dict,
                     audits: list[dict], json_count: int, split_info: dict) -> str:
    n = len(rows)
    any_lesion_n = sum(a["any_lesion"] for a in audits)
    boston_bad = [a for a in audits if a["boston_consistent"] is False]
    frame_rows = sum(a["frames_indexed"] for a in audits)
    actual_frames = len(list((data_root / "frames").glob("*.*"))) if (data_root / "frames").exists() else 0
    site_labels = 0
    selected_ids = {r["case_id"] for r in rows}
    frame_index_path = data_root / "labels" / "frame_index.csv"
    with frame_index_path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r.get("case_id") in selected_ids and r.get("site_label", "").strip():
                site_labels += 1
    missing_images = []
    for row in rows:
        for fr in frames_by_case.get(row["case_id"], []):
            if not resolve_frame_path(data_root, fr).exists():
                missing_images.append(fr["frame_id"])

    label_counts = {}
    for name, col in LESION_LABELS.items():
        label_counts[name] = sum(str(r.get(col)).lower() == "true" for r in rows)
    label_counts["ulcer_exploratory"] = sum(str(r.get("ulcer")).lower() == "true" for r in rows)
    label_counts["colitis_exploratory"] = sum(str(r.get("colitis")).lower() == "true" for r in rows)

    txt_counts: collections.Counter = collections.Counter()
    txt_nonempty: collections.Counter = collections.Counter()
    for row in rows:
        p = data_root / "cases" / f"{row['case_id']}.txt"
        if p.exists():
            fields, _ = parse_report(read_text(p))
            for k in SCALAR_KEYS:
                if k in fields:
                    txt_counts[k] += 1
                    if fields[k]:
                        txt_nonempty[k] += 1

    lines = [
        "# 数据审计报告\n",
        f"- 数据集路径：`{data_root}`",
        f"- Split：`{split_info.get('split')}` ({n}/{split_info.get('n_total')} 例)",
        f"- 选中 TXT 病例数：**{n}**",
        f"- 选中关键帧数：**{frame_rows}**（目录总文件数 {actual_frames}）",
        f"- 缺失关键帧文件：**{len(missing_images)}**",
        f"- `site_label` 非空帧数：**{site_labels}/{frame_rows}**",
        f"- 生成 JSON Scaffold：**{json_count}**",
        f"- 有至少一种病灶标签的病例：**{any_lesion_n}/{n}**\n",
        "## 标签统计\n",
        "| 标签 | 正例数 | 占比 | 说明 |",
        "|---|---:|---:|---|",
    ]
    for name in LESION_LABELS:
        cnt = label_counts[name]
        pct = f"{100.0 * cnt / n:.1f}%" if n else "N/A"
        lines.append(f"| {name} | {cnt} | {pct} | 主要评价 |")
    for name, key in (("ulcer", "ulcer_exploratory"), ("colitis", "colitis_exploratory")):
        cnt = label_counts[key]
        pct = f"{100.0 * cnt / n:.1f}%" if n else "N/A"
        lines.append(f"| {name} | {cnt} | {pct} | 探索性 |")
    lines.append(f"\n- 波士顿评分文本与分项不一致：**{len(boston_bad)}** 例\n")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    ap.add_argument("--out", default=str(PACKAGE_ROOT))
    ap.add_argument("--config-dir", default=str(PACKAGE_ROOT / "configs"))
    ap.add_argument("--split-file", default=None, help="optional CSV from make_splits.py")
    ap.add_argument("--split", default="all", help="all | train | val | test | dev")
    ap.add_argument("--expected-n", type=int, default=0,
                    help="if >0, assert total cases in cases.csv equals this count")
    args = ap.parse_args()

    data_root = pathlib.Path(args.data_root).resolve()
    out = pathlib.Path(args.out).resolve()
    cfg_dir = pathlib.Path(args.config_dir).resolve()
    approval = load_approval(cfg_dir / "approval.json")
    all_rows = load_cases(data_root)
    if not all_rows:
        raise SystemExit(f"no cases found in {data_root / 'labels' / 'cases.csv'}")
    if args.expected_n > 0 and len(all_rows) != args.expected_n:
        raise SystemExit(f"expected {args.expected_n} cases, found {len(all_rows)}")

    rows, split_info = filter_rows_by_split(all_rows, args.split_file, args.split)
    frames_by_case = load_frames(data_root)

    scaffold_dir = out / "json_scaffold"
    scaffold_dir.mkdir(parents=True, exist_ok=True)
    audits = []
    for row in rows:
        obj, audit = build_case(row, frames_by_case.get(row["case_id"], []), data_root, approval)
        dump_json(scaffold_dir / f"{row['case_id']}.json", obj)
        audits.append(audit)

    missing_frame_count = sum(
        1 for r in rows for fr in frames_by_case.get(r["case_id"], [])
        if not resolve_frame_path(data_root, fr).exists()
    )
    summary = {
        "dataset": str(data_root),
        "split": split_info,
        "n_cases": len(rows),
        "n_frames_indexed": sum(a["frames_indexed"] for a in audits),
        "n_json_scaffolds": len(audits),
        "n_any_lesion": sum(a["any_lesion"] for a in audits),
        "n_boston_inconsistent": sum(a["boston_consistent"] is False for a in audits),
        "n_missing_frame_files": missing_frame_count,
        "audits": audits,
    }
    dump_json(out / "audit" / "build_summary.json", summary)
    audit_md = build_data_audit(
        data_root, rows, frames_by_case, audits, summary["n_json_scaffolds"], split_info
    )
    (out / "data_audit.md").write_text(audit_md, encoding="utf-8")
    print(f"built {summary['n_json_scaffolds']} scaffolds (split={split_info['split']}) at {scaffold_dir}")
    print(f"data audit: {out / 'data_audit.md'}")


if __name__ == "__main__":
    main()
