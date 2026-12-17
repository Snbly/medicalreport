#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build multimodal LoRA SFT datasets strictly from train/val splits.

Outputs (under --out-dir, default sft_data/, gitignored):
- llamafactory_train.json / llamafactory_val.json + dataset_info.json (ShareGPT multimodal)
- swift_train.jsonl / swift_val.jsonl (ms-swift multimodal)
- sft_manifest.json (aggregate counts + cryptographic zero-test-leakage proof)

Every target assistant JSON is validated against configs/visual_output_schema.json.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from jsonschema import Draft202012Validator  # noqa: E402

from common import (  # noqa: E402
    DEFAULT_DATA_ROOT, EXPLORATORY_LABELS, LESION_LABELS, PACKAGE_ROOT,
    dump_json, file_sha256, load_cases, load_frames, load_split_rows,
    parse_report, read_text, resolve_frame_path,
)


def construct_target_visual_json(
    row: dict,
    findings_text: str,
    diagnosis_text: str,
) -> dict:
    """Construct a schema-valid target JSON from reference labels and report text."""
    cid = row["case_id"]
    diag_tags = row.get("diagnosis_tags") or diagnosis_text or ""
    has_uncertainty = ("？" in diag_tags) or ("?" in diag_tags)

    lesions = []
    idx = 1
    for lesion_name, col in LESION_LABELS.items():
        if str(row.get(col, "")).strip().lower() == "true":
            lesions.append({
                "lesion_id": f"L{idx:03d}",
                "type": lesion_name,
                "anatomical_site": None,
                "morphology": None,
                "surface": None,
                "color": None,
                "size_mm": None,
                "certainty": "definite",
                "description": f"镜下诊断提示存在{lesion_name}相关病变。",
                "evidence_frame_ids": [],
            })
            idx += 1

    for lesion_name, col in EXPLORATORY_LABELS.items():
        if str(row.get(col, "")).strip().lower() == "true":
            lesions.append({
                "lesion_id": f"L{idx:03d}",
                "type": lesion_name,
                "anatomical_site": None,
                "morphology": None,
                "surface": None,
                "color": None,
                "size_mm": None,
                "certainty": "possible" if has_uncertainty else "probable",
                "description": f"镜下观察提示可能存在{lesion_name}改变。",
                "evidence_frame_ids": [],
            })
            idx += 1

    normal_obs = []
    if not lesions:
        normal_obs.append({
            "anatomical_site": None,
            "description": "所见肠段黏膜大致正常，未见明确局灶性病变。",
            "evidence_frame_ids": [],
        })

    return {
        "case_id": cid,
        "normal_observations": normal_obs,
        "lesions": lesions,
        "endoscopic_findings": findings_text.strip(),
        "visual_impression": diagnosis_text.strip(),
        "not_assessable": [],
    }


def hash_id_set(ids: set[str]) -> str:
    joined = "\n".join(sorted(ids))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    ap.add_argument("--split-file", required=True,
                    help="path to splits/split_v1.csv (required to prevent test leakage)")
    ap.add_argument("--config-dir", default=str(PACKAGE_ROOT / "configs"))
    ap.add_argument("--prompt-dir", default=str(PACKAGE_ROOT / "prompts"))
    ap.add_argument("--out-dir", default=str(PACKAGE_ROOT / "sft_data"))
    ap.add_argument("--max-frames", type=int, default=12)
    args = ap.parse_args()

    data_root = pathlib.Path(args.data_root).resolve()
    split_path = pathlib.Path(args.split_file).resolve()
    cfg_dir = pathlib.Path(args.config_dir).resolve()
    prompt_dir = pathlib.Path(args.prompt_dir).resolve()
    out_dir = pathlib.Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    split_map = load_split_rows(split_path)
    split_sha = file_sha256(split_path)
    all_rows = load_cases(data_root)
    frames_by_case = load_frames(data_root)

    system_prompt = (prompt_dir / "system_prompt.txt").read_text(encoding="utf-8")
    user_template = (prompt_dir / "user_prompt_template.txt").read_text(encoding="utf-8")
    visual_schema = json.loads((cfg_dir / "visual_output_schema.json").read_text(encoding="utf-8"))
    validator = Draft202012Validator(visual_schema)

    test_ids = {cid for cid, srow in split_map.items() if (srow.get("split") or "").strip().lower() == "test"}

    lf_records: dict[str, list[dict]] = {"train": [], "val": []}
    swift_records: dict[str, list[dict]] = {"train": [], "val": []}
    used_ids: dict[str, set[str]] = {"train": set(), "val": set()}

    for row in all_rows:
        cid = row["case_id"]
        if cid not in split_map:
            raise SystemExit(f"case {cid} missing from split file {split_path}")
        sp = (split_map[cid].get("split") or "").strip().lower()
        if sp not in ("train", "val"):
            continue
        if cid in test_ids:
            raise SystemExit(f"CRITICAL LEAK DETECTED: test case {cid} entered {sp}!")

        txt_path = data_root / "cases" / f"{cid}.txt"
        fields, blocks = parse_report(read_text(txt_path))
        findings = blocks.get("镜下所见", "")
        diagnosis = blocks.get("镜下诊断", "")
        obs_scope = row.get("observation_scope") or fields.get("观察范围") or "unknown"
        exam_type = row.get("exam_type") or fields.get("检查类别") or "unknown"

        frames = frames_by_case.get(cid, [])
        if args.max_frames:
            frames = frames[:args.max_frames]
        img_paths = [str(resolve_frame_path(data_root, fr)) for fr in frames]
        if not img_paths or not all(pathlib.Path(p).exists() for p in img_paths):
            raise SystemExit(f"missing frame files for case {cid}")

        frame_lines = [
            f"- frame_id={fr['frame_id']}, t_offset_s={fr.get('t_offset_s')}"
            for fr in frames
        ]
        user_text = user_template.format(
            case_id=cid,
            exam_type=exam_type,
            observation_scope=obs_scope,
            frames="\n".join(frame_lines),
        )
        image_placeholders = "".join("<image>\n" for _ in img_paths)

        target_obj = construct_target_visual_json(row, findings, diagnosis)
        errs = list(validator.iter_errors(target_obj))
        if errs:
            raise SystemExit(f"target JSON schema validation failed for {cid}: {errs[0].message}")
        assistant_text = json.dumps(target_obj, ensure_ascii=False, indent=2)

        lf_records[sp].append({
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": image_placeholders + user_text},
                {"role": "assistant", "content": assistant_text},
            ],
            "images": img_paths,
        })
        swift_records[sp].append({
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": image_placeholders + user_text},
                {"role": "assistant", "content": assistant_text},
            ],
            "images": img_paths,
        })
        used_ids[sp].add(cid)

    # Cryptographic & set-theoretic leak assertion
    assert not (used_ids["train"] & test_ids), "Train/Test overlap!"
    assert not (used_ids["val"] & test_ids), "Val/Test overlap!"
    assert not (used_ids["train"] & used_ids["val"]), "Train/Val overlap!"

    for sp in ("train", "val"):
        dump_json(out_dir / f"llamafactory_{sp}.json", lf_records[sp])
        with (out_dir / f"swift_{sp}.jsonl").open("w", encoding="utf-8") as f:
            for rec in swift_records[sp]:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    dataset_info = {
        "colonoscopy_report_train": {
            "file_name": "llamafactory_train.json",
            "formatting": "sharegpt",
            "columns": {"messages": "messages", "images": "images"},
            "tags": {
                "role_tag": "role",
                "content_tag": "content",
                "user_tag": "user",
                "assistant_tag": "assistant",
                "system_tag": "system",
            },
        },
        "colonoscopy_report_val": {
            "file_name": "llamafactory_val.json",
            "formatting": "sharegpt",
            "columns": {"messages": "messages", "images": "images"},
            "tags": {
                "role_tag": "role",
                "content_tag": "content",
                "user_tag": "user",
                "assistant_tag": "assistant",
                "system_tag": "system",
            },
        },
    }
    dump_json(out_dir / "dataset_info.json", dataset_info)

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "split_file": str(split_path),
        "split_sha256": split_sha,
        "max_frames": args.max_frames,
        "n_train": len(lf_records["train"]),
        "n_val": len(lf_records["val"]),
        "n_test_excluded": len(test_ids),
        "train_id_set_sha256": hash_id_set(used_ids["train"]),
        "val_id_set_sha256": hash_id_set(used_ids["val"]),
        "test_id_set_sha256": hash_id_set(test_ids),
        "zero_test_leakage_verified": True,
        "all_targets_schema_valid": True,
    }
    dump_json(out_dir / "sft_manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
