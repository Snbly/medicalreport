#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared utilities for the colonoscopy report pipeline (v2).

All paths are explicit; this module never writes to the source dataset.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import pathlib
import re
import urllib.parse
from typing import Any

PACKAGE_ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = pathlib.Path(
    os.environ.get("DATA_ROOT", "/root/workspace/data/medical_report")
)
SCHEMA_VERSION = "1.0"

SCALAR_KEYS = [
    "病人来源", "检查类别", "报告医师", "报告医师2", "检查", "性别", "年龄",
    "词库种类", "送检科室", "活检次数", "助手", "检查项目", "阳性", "收费额",
    "申请医师", "是否送病理", "是否录像", "观察范围", "病理符合", "送诊类型",
    "肠道评分", "到达回盲部", "JJSC", "TJSCEx", "退镜时长", "检出早癌",
    "检出腺瘤", "IsStructured", "JCSC", "检查完整", "内窥镜类型", "报告标题",
    "CAType", "送病理", "已打印", "DHPTReason", "治疗项目", "Hp判断",
]

BLOCK_END_KEYS = {
    "镜下所见": ["镜下诊断"],
    "镜下诊断": ["检查类别"],
    "临床诊断": ["送检科室"],
    "建议": ["助手"],
    "活检部位": ["活检部位（无标本号）", "活检次数"],
    "活检部位（无标本号）": ["活检次数"],
}

LESION_LABELS = {
    "polyp": "polyps",
    "hemorrhoid": "hemorrhoid",
    "diverticulum": "diverticulosis",
    "erosion": "erosion",
    "scar": "scar",
}

EXPLORATORY_LABELS = {
    "ulcer": "ulcer",
    "inflammation": "colitis",
}

TYPE_ALIASES = {
    "polyp": "polyp", "息肉": "polyp", "结肠息肉": "polyp", "直肠息肉": "polyp",
    "腺瘤": "polyp",
    "hemorrhoid": "hemorrhoid", "内痔": "hemorrhoid", "混合痔": "hemorrhoid",
    "痔": "hemorrhoid", "痔疮": "hemorrhoid",
    "diverticulum": "diverticulum", "憩室": "diverticulum", "结肠憩室": "diverticulum",
    "erosion": "erosion", "糜烂": "erosion",
    "scar": "scar", "瘢痕": "scar", "疤痕": "scar",
    "ulcer": "ulcer", "溃疡": "ulcer",
    "inflammation": "inflammation", "炎症": "inflammation", "结肠炎": "inflammation",
    "红斑": "erythema", "充血": "erythema", "erythema": "erythema",
    "出血": "bleeding", "bleeding": "bleeding",
    "其他": "other", "other": "other",
}

DEFINITE_VALUES = {
    "definite", "certain", "confirmed", "明确", "确定", "肯定",
}
POSSIBLE_VALUES = {
    "possible", "probable", "likely", "suspected", "suspicious",
    "疑似", "可能", "不确定",
}

LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def is_loopback_url(url: str) -> bool:
    if not url:
        return False
    host = (urllib.parse.urlparse(url).hostname or "").strip().lower()
    return host in LOOPBACK_HOSTS


def file_sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return "".join(norm_text(v) for v in value)
    if isinstance(value, dict):
        return "".join(norm_text(v) for v in value.values())
    return re.sub(r"\s+", "", str(value))


def read_text(path: pathlib.Path) -> str:
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8-sig", errors="replace")


def extract_block(text: str, key: str) -> str:
    ends = BLOCK_END_KEYS.get(key)
    if not ends:
        raise KeyError(f"no end keys for block {key!r}")
    end_pat = "|".join(re.escape(x) for x in ends)
    m = re.search(rf"(?ms)^{re.escape(key)}[：:](.*?)(?=^(?:{end_pat})[：:]|\Z)", text)
    return m.group(1).strip() if m else ""


def parse_report(text: str) -> tuple[dict[str, str], dict[str, str]]:
    """Return (scalar fields, block fields)."""
    fields: dict[str, str] = {}
    for key in SCALAR_KEYS:
        m = re.search(rf"(?m)^{re.escape(key)}[：:](.*)$", text)
        if m:
            fields[key] = m.group(1).strip()
    blocks = {
        key: extract_block(text, key)
        for key in BLOCK_END_KEYS
    }
    return fields, blocks


def parse_bool(value: Any) -> bool | None:
    if value is None or str(value).strip() == "":
        return None
    v = str(value).strip().lower()
    if v in {"true", "1", "yes", "是", "有"}:
        return True
    if v in {"false", "0", "no", "否", "无"}:
        return False
    return None


def parse_int(value: Any) -> int | None:
    if value is None or str(value).strip() == "":
        return None
    m = re.search(r"-?\d+", str(value))
    return int(m.group()) if m else None


def parse_float(value: Any) -> float | None:
    if value is None or str(value).strip() == "":
        return None
    try:
        return float(value)
    except ValueError:
        m = re.search(r"-?\d+(?:\.\d+)?", str(value))
        return float(m.group()) if m else None


def split_pipe(value: Any) -> list[str]:
    if not value:
        return []
    return [x.strip() for x in str(value).split("|") if x.strip()]


def parse_boston(text: str) -> tuple[list[int] | None, int | None]:
    m = re.search(
        r"波士顿评分盲肠和升结肠(\d+)[，,]肝曲横结肠脾曲(\d+)[，,]降乙直肠(\d+)[，,]总分(\d+)",
        text,
    )
    if not m:
        return None, None
    parts = [int(m.group(i)) for i in range(1, 4)]
    return parts, int(m.group(4))


def prep_description(findings: str) -> str:
    m = re.search(r"可见[^。\n]*粪[^。\n]*。", findings)
    if not m:
        m = re.search(r"[^。\n]*粪[^。\n]*。", findings)
    return m.group(0).strip() if m else ""


def parse_biopsy_sites(block: str) -> list[str]:
    if not block:
        return []
    sites = []
    for line in block.splitlines():
        m = re.match(r"^[A-Za-z]+\s*[：:]\s*(.+)$", line.strip())
        if m:
            sites.append(m.group(1).strip())
    if sites:
        return sites
    return [x.strip() for x in re.split(r"[；;\n]+", block) if x.strip()]


def lesion_type(value: Any) -> str:
    if value is None:
        return "other"
    v = str(value).strip().lower()
    if v in TYPE_ALIASES:
        return TYPE_ALIASES[v]
    for key, mapped in TYPE_ALIASES.items():
        if key and key in v:
            return mapped
    return "other"


def certainty_of(lesion: dict) -> str:
    raw = lesion.get("certainty")
    if raw is None:
        raw = lesion.get("confidence_label")
    if raw is None:
        return "unknown"
    v = str(raw).strip().lower()
    if v in DEFINITE_VALUES:
        return "definite"
    if v in POSSIBLE_VALUES:
        return "possible"
    try:
        score = float(raw)
        if score >= 0.8:
            return "definite"
        if score >= 0.5:
            return "possible"
        return "uncertain"
    except (TypeError, ValueError):
        return "unknown"


def char_rouge_l(reference: Any, prediction: Any) -> dict[str, float]:
    ref = list(norm_text(reference))
    pred = list(norm_text(prediction))
    if not ref or not pred:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "lcs": 0}
    prev = [0] * (len(pred) + 1)
    for rc in ref:
        cur = [0] * (len(pred) + 1)
        for j, pc in enumerate(pred, 1):
            cur[j] = prev[j - 1] + 1 if rc == pc else max(prev[j], cur[j - 1])
        prev = cur
    lcs = prev[-1]
    p = lcs / len(pred)
    r = lcs / len(ref)
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return {"precision": round(p, 6), "recall": round(r, 6),
            "f1": round(f1, 6), "lcs": lcs}


def load_cases(data_root: pathlib.Path) -> list[dict[str, str]]:
    with (data_root / "labels" / "cases.csv").open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_frames(data_root: pathlib.Path) -> dict[str, list[dict[str, str]]]:
    out: dict[str, list[dict[str, str]]] = {}
    with (data_root / "labels" / "frame_index.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            out.setdefault(row["case_id"], []).append(row)
    for rows in out.values():
        rows.sort(key=lambda r: float(r.get("t_offset_s") or 0))
    return out


def resolve_frame_path(data_root: pathlib.Path, frame_row: dict[str, str]) -> pathlib.Path:
    rel = (frame_row.get("file_path") or frame_row.get("image_path") or "").strip()
    if rel:
        cand = pathlib.Path(rel)
        if not cand.is_absolute():
            cand = data_root / cand
        if cand.exists():
            return cand
    fid = frame_row["frame_id"]
    for ext in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
        cand = data_root / "frames" / f"{fid}{ext}"
        if cand.exists():
            return cand
    return data_root / "frames" / f"{fid}.jpg"


def load_split_rows(split_file: pathlib.Path) -> dict[str, dict[str, str]]:
    with split_file.open(encoding="utf-8-sig", newline="") as f:
        return {row["case_id"]: row for row in csv.DictReader(f)}


def parse_split_spec(split_spec: str | None) -> set[str] | None:
    if not split_spec or split_spec.strip().lower() in {"all", "*"}:
        return None
    wanted: set[str] = set()
    for part in split_spec.split(","):
        token = part.strip().lower()
        if not token:
            continue
        if token == "dev":
            wanted.update({"train", "val"})
        else:
            wanted.add(token)
    return wanted or None


def filter_rows_by_split(
    rows: list[dict[str, str]],
    split_file: str | pathlib.Path | None,
    split_spec: str | None,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    wanted = parse_split_spec(split_spec)
    if not split_file:
        if wanted is not None:
            raise SystemExit(
                f"--split {split_spec!r} requires --split-file <path/to/split_v1.csv>"
            )
        return rows, {
            "split": "all",
            "split_file": None,
            "split_sha256": None,
            "n_total": len(rows),
            "n_selected": len(rows),
        }
    sp_path = pathlib.Path(split_file).resolve()
    if not sp_path.exists():
        raise SystemExit(f"split file not found: {sp_path}")
    split_map = load_split_rows(sp_path)
    sha = file_sha256(sp_path)
    missing = [r["case_id"] for r in rows if r["case_id"] not in split_map]
    if missing:
        raise SystemExit(
            f"{len(missing)} case(s) in cases.csv missing from {sp_path.name}: {missing[:5]}"
        )
    if wanted is None:
        selected = rows
    else:
        selected = []
        for r in rows:
            srow = split_map[r["case_id"]]
            sp_val = (srow.get("split") or "").strip().lower()
            fold_val = f"fold_{(srow.get('fold') or '').strip()}"
            if sp_val in wanted or fold_val in wanted:
                selected.append(r)
    return selected, {
        "split": split_spec or "all",
        "split_file": str(sp_path),
        "split_sha256": sha,
        "n_total": len(rows),
        "n_selected": len(selected),
    }


def load_approval(config_path: pathlib.Path) -> dict:
    if not config_path.exists():
        return {
            "ethics_approval_id": "",
            "data_security_approval_id": "",
            "no_export_commitment": "",
            "approved": False,
        }
    return json.loads(config_path.read_text(encoding="utf-8"))


def approval_blockers(cfg: dict) -> list[str]:
    blockers = []
    if not cfg.get("ethics_approval_id"):
        blockers.append("ethics_approval_id is blank")
    if not cfg.get("data_security_approval_id"):
        blockers.append("data_security_approval_id is blank")
    if not cfg.get("no_export_commitment"):
        blockers.append("no_export_commitment is blank")
    if not cfg.get("approved"):
        blockers.append("approved is false")
    return blockers


def dump_json(path: pathlib.Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def safe_mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 6) if values else None
