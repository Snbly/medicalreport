#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run local vLLM vision-language inference on colonoscopy keyframes.

Features in v2:
- Strictly local-only by default (refuses remote URLs unless --allow-remote-api).
- Decouples package config/prompt directories from --out run directories.
- Supports --split-file / --split filtering (train / val / test / dev).
- Catches HTTP/network/timeout exceptions per case so one error never aborts a batch.
- Supports --skip-existing (resumable runs) and --workers N (concurrent requests to vLLM).
- Optional --guided-json to pass vLLM JSON schema guided decoding.
"""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
import mimetypes
import pathlib
import re
import sys
import threading
import time
from datetime import datetime, timezone

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import requests  # noqa: E402
from jsonschema import Draft202012Validator  # noqa: E402

from common import (  # noqa: E402
    DEFAULT_DATA_ROOT, PACKAGE_ROOT, approval_blockers, dump_json,
    filter_rows_by_split, is_loopback_url, load_approval, load_cases,
    load_frames, parse_report, read_text, resolve_frame_path,
)
from api_credentials import (  # noqa: E402
    API_BASE_URL as DEFAULT_API_BASE_URL,
    API_KEY as DEFAULT_API_KEY,
    API_MODEL as DEFAULT_API_MODEL,
    API_PROVIDER as DEFAULT_API_PROVIDER,
)


def sha12(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def prompt_version(system_prompt: str, user_template: str) -> str:
    return sha12(system_prompt + "\n---USER---\n" + user_template)


def frame_manifest(data_root: pathlib.Path, rows: list[dict], frames_by_case: dict,
                   max_frames: int = 0) -> tuple[list[dict], list[dict]]:
    try:
        from PIL import Image
    except Exception:  # noqa: BLE001
        Image = None
    manifest = []
    cases = []
    for row in rows:
        cid = row["case_id"]
        frames = frames_by_case.get(cid, [])
        if max_frames:
            frames = frames[:max_frames]
        case_frames = []
        for fr in frames:
            p = resolve_frame_path(data_root, fr)
            width = height = None
            if p.exists() and Image is not None:
                try:
                    with Image.open(p) as im:
                        width, height = im.size
                except Exception:  # noqa: BLE001
                    pass
            rec = {
                "case_id": cid,
                "frame_id": fr["frame_id"],
                "frame_no": fr.get("frame_no"),
                "t_offset_s": fr.get("t_offset_s"),
                "image_path": str(p),
                "exists": p.exists(),
                "bytes": p.stat().st_size if p.exists() else 0,
                "width": width,
                "height": height,
            }
            manifest.append(rec)
            case_frames.append(rec)

        obs_scope = row.get("observation_scope")
        if not obs_scope:
            txt_p = data_root / "cases" / f"{cid}.txt"
            if txt_p.exists():
                fields, _ = parse_report(read_text(txt_p))
                obs_scope = fields.get("观察范围")

        cases.append({
            "case_id": cid,
            "exam_type": row.get("exam_type") or "unknown",
            "observation_scope": obs_scope or "unknown",
            "n_frames": len(case_frames),
            "all_frames_exist": all(x["exists"] for x in case_frames),
            "frame_ids": [x["frame_id"] for x in case_frames],
            "frames": case_frames,
        })
    return manifest, cases


def write_manifest_csv(path: pathlib.Path, manifest: list[dict]) -> None:
    fields = ["case_id", "frame_id", "frame_no", "t_offset_s", "image_path",
              "exists", "bytes", "width", "height"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for rec in manifest:
            w.writerow({k: rec.get(k) for k in fields})


def safe_json(text: str) -> dict | None:
    s = text.strip()
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL).strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    start, end = s.find("{"), s.rfind("}")
    if start == -1 or end == -1 or end < start:
        return None
    try:
        obj = json.loads(s[start:end + 1])
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def build_messages(case: dict, system_prompt: str, user_template: str) -> tuple[list[dict], list[dict]]:
    cid = case["case_id"]
    frames = case["frames"]
    lines = [
        f"- frame_id={f['frame_id']}, t_offset_s={f['t_offset_s']}"
        for f in frames
    ]
    user_text = user_template.format(
        case_id=cid,
        exam_type=case.get("exam_type") or "unknown",
        observation_scope=case.get("observation_scope") or "unknown",
        frames="\n".join(lines),
    )
    content = []
    for f in frames:
        img_path = pathlib.Path(f["image_path"])
        mime, _ = mimetypes.guess_type(img_path.name)
        mime = mime or "image/jpeg"
        b64 = base64.b64encode(img_path.read_bytes()).decode()
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:{mime};base64,{b64}"},
        })
    content.append({"type": "text", "text": user_text})
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": content},
    ], frames


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    ap.add_argument("--api-config", default=str(PACKAGE_ROOT / "configs" / "models" / "lingshu7b_local.json"))
    ap.add_argument("--config-dir", default=str(PACKAGE_ROOT / "configs"))
    ap.add_argument("--prompt-dir", default=str(PACKAGE_ROOT / "prompts"))
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--split-file", default=None)
    ap.add_argument("--split", default="all")
    ap.add_argument("--dry-run", action="store_true",
                    help="build manifests only; never call the model")
    ap.add_argument("--case-ids", default="",
                    help="comma-separated case ids for targeted run/retry")
    ap.add_argument("--max-frames", type=int, default=0, help="0 = all available frames")
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--presence-penalty", type=float, default=None)
    ap.add_argument("--repetition-penalty", type=float, default=None)
    ap.add_argument("--guided-json", action="store_true",
                    help="pass visual_output_schema to vLLM guided_json")
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--workers", type=int, default=1,
                    help="concurrent requests to local vLLM server")
    ap.add_argument("--skip-existing", action="store_true",
                    help="skip cases that already have a schema-valid visual report")
    ap.add_argument("--allow-remote-api", action="store_true",
                    help="required to send data to non-loopback endpoints")
    ap.add_argument("--override-approval", action="store_true")
    ap.add_argument("--override-reason",
                    default="explicit user override")
    ap.add_argument("--out", default=str(PACKAGE_ROOT))
    args = ap.parse_args()

    out = pathlib.Path(args.out).resolve()
    data_root = pathlib.Path(args.data_root).resolve()
    cfg_dir = pathlib.Path(args.config_dir).resolve()
    prompt_dir = pathlib.Path(args.prompt_dir).resolve()
    api_cfg_path = pathlib.Path(args.api_config)
    api_cfg = json.loads(api_cfg_path.read_text(encoding="utf-8")) if api_cfg_path.exists() else {}

    base_url = args.base_url or api_cfg.get("base_url") or DEFAULT_API_BASE_URL
    model_name = args.model or api_cfg.get("model") or DEFAULT_API_MODEL
    api_key = args.api_key or api_cfg.get("api_key") or DEFAULT_API_KEY
    provider = api_cfg.get("provider") or DEFAULT_API_PROVIDER
    timeout_s = int(api_cfg.get("timeout_s") or 600)

    max_tokens = args.max_tokens if args.max_tokens is not None else int(api_cfg.get("max_tokens", 1600))
    temperature = args.temperature if args.temperature is not None else float(api_cfg.get("temperature", 0.2))
    top_p = args.top_p if args.top_p is not None else float(api_cfg.get("top_p", 0.8))
    top_k = api_cfg.get("top_k", 20)
    presence_penalty = (
        args.presence_penalty if args.presence_penalty is not None
        else float(api_cfg.get("presence_penalty", 0.0))
    )
    repetition_penalty = (
        args.repetition_penalty if args.repetition_penalty is not None
        else float(api_cfg.get("repetition_penalty", 1.05))
    )
    chat_template_kwargs = api_cfg.get("chat_template_kwargs")

    is_local = is_loopback_url(base_url)
    data_egress = "local_loopback_only" if is_local else "remote_external"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    approval = load_approval(cfg_dir / "approval.json")
    blockers = approval_blockers(approval)

    system_prompt = (prompt_dir / "system_prompt.txt").read_text(encoding="utf-8")
    user_template = (prompt_dir / "user_prompt_template.txt").read_text(encoding="utf-8")
    pver = prompt_version(system_prompt, user_template)

    all_rows = load_cases(data_root)
    rows, split_info = filter_rows_by_split(all_rows, args.split_file, args.split)
    frames_by_case = load_frames(data_root)

    if args.case_ids:
        wanted = [x.strip() for x in args.case_ids.split(",") if x.strip()]
        rows = [r for r in rows if r["case_id"] in wanted]
        if len(rows) != len(set(wanted)):
            missing = sorted(set(wanted) - {r["case_id"] for r in rows})
            raise SystemExit(f"requested cases missing from active split: {missing}")

    manifest, cases = frame_manifest(data_root, rows, frames_by_case, args.max_frames)
    write_manifest_csv(out / "inference" / "input_manifest.csv", manifest)
    dump_json(out / "inference" / "input_manifest.json", {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "data_root": str(data_root),
        "split": split_info,
        "n_cases": len(cases),
        "n_frames": len(manifest),
        "all_frames_exist": all(x["exists"] for x in manifest),
        "cases": cases,
    })
    dump_json(out / "inference" / "inference_config.json", {
        "model": model_name,
        "base_url": base_url,
        "provider": provider,
        "data_egress": data_egress,
        "split": split_info,
        "prompt_version": pver,
        "max_frames": args.max_frames or "all",
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "presence_penalty": presence_penalty,
        "repetition_penalty": repetition_penalty,
        "chat_template_kwargs": chat_template_kwargs,
        "guided_json": bool(args.guided_json),
        "workers": args.workers,
    })

    bad = [x for x in manifest if not x["exists"]]
    print(f"split={split_info['split']} cases={len(cases)} frames={len(manifest)} "
          f"missing_frames={len(bad)} egress={data_egress} prompt_version={pver}")
    if bad:
        print("MISSING FRAMES:", [x["frame_id"] for x in bad][:20])
        raise SystemExit(1)

    if args.dry_run:
        dump_json(out / "logs" / "inference_dry_run.json", {
            "status": "dry_run_ok",
            "split": split_info,
            "n_cases": len(cases),
            "n_frames": len(manifest),
            "data_egress": data_egress,
            "real_inference_started": False,
        })
        print("dry-run complete; no model call, no report generation.")
        return

    if not is_local:
        if not args.allow_remote_api:
            raise SystemExit(
                f"REFUSED: endpoint {base_url!r} is not local loopback (127.0.0.1/localhost). "
                "Patient images must remain on the server. Pass --allow-remote-api only if approved."
            )
        if blockers and not args.override_approval:
            dump_json(out / "logs" / "inference_blocked.json", {
                "status": "blocked_remote_api",
                "base_url": base_url,
                "approval_blockers": blockers,
            })
            raise SystemExit(f"REMOTE INFERENCE BLOCKED: {blockers}")

    visual_schema = json.loads((cfg_dir / "visual_output_schema.json").read_text(encoding="utf-8"))
    validator = Draft202012Validator(visual_schema)
    raw_dir = out / "inference" / "raw_responses"
    vis_dir = out / "visual_reports"
    log_dir = out / "logs"
    raw_dir.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "inference.jsonl"
    if not args.skip_existing and not args.case_ids and log_path.exists():
        log_path.unlink()

    log_lock = threading.Lock()

    def process_case(case: dict) -> dict:
        cid = case["case_id"]
        existing_vis = vis_dir / f"{cid}.json"
        if args.skip_existing and existing_vis.exists():
            try:
                existing_obj = json.loads(existing_vis.read_text(encoding="utf-8"))
                if not list(validator.iter_errors(existing_obj)):
                    return {"case_id": cid, "status": "skipped_existing"}
            except Exception:  # noqa: BLE001
                pass

        messages, frames = build_messages(case, system_prompt, user_template)
        payload: dict = {
            "model": model_name,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "presence_penalty": presence_penalty,
            "repetition_penalty": repetition_penalty,
        }
        if top_k is not None:
            payload["top_k"] = top_k
        if chat_template_kwargs is not None:
            payload["chat_template_kwargs"] = chat_template_kwargs
        if args.guided_json:
            payload["guided_json"] = visual_schema

        attempts = []
        parsed = None
        schema_errs: list[str] = []
        for attempt in range(args.retries + 1):
            t0 = time.time()
            status_code = None
            text = ""
            usage = None
            err_msg = None
            try:
                r = requests.post(
                    base_url.rstrip("/") + "/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=timeout_s,
                )
                status_code = r.status_code
                if r.status_code == 200:
                    body = r.json()
                    usage = body.get("usage")
                    text = (body.get("choices", [{}])[0].get("message", {}) or {}).get("content") or ""
                else:
                    err_msg = f"HTTP {r.status_code}: {r.text[:500]}"
            except Exception as exc:  # noqa: BLE001
                err_msg = f"{type(exc).__name__}: {exc}"
            latency = round(time.time() - t0, 2)
            parsed = safe_json(text) if text else None
            schema_errs = []
            if parsed is not None:
                parsed["case_id"] = cid
                errs = sorted(validator.iter_errors(parsed), key=lambda e: list(e.path))
                schema_errs = [e.message for e in errs[:20]]
            attempts.append({
                "attempt": attempt + 1,
                "status_code": status_code,
                "latency_s": latency,
                "usage": usage,
                "error": err_msg,
                "raw_text": text,
                "parsed": parsed,
                "schema_errors": schema_errs,
            })
            if parsed is not None and not schema_errs:
                break
            if attempt < args.retries:
                time.sleep(min(2 ** attempt, 8))

        raw = {
            "case_id": cid,
            "model": model_name,
            "base_url": base_url,
            "provider": provider,
            "data_egress": data_egress,
            "prompt_version": pver,
            "frames": [f["frame_id"] for f in frames],
            "n_frames": len(frames),
            "request_params": {k: v for k, v in payload.items() if k not in ("messages", "guided_json")},
            "guided_json": bool(args.guided_json),
            "attempts": attempts,
            "final_parsed": parsed,
        }
        dump_json(raw_dir / f"{cid}.json", raw)
        if parsed is None:
            last_err = attempts[-1].get("error") if attempts else None
            log = {"case_id": cid, "status": "parse_failed", "attempts": len(attempts), "error": last_err}
        elif schema_errs:
            log = {"case_id": cid, "status": "schema_failed", "attempts": len(attempts), "errors": schema_errs}
        else:
            dump_json(vis_dir / f"{cid}.json", parsed)
            log = {
                "case_id": cid,
                "status": "ok",
                "attempts": len(attempts),
                "latency_s": attempts[-1]["latency_s"],
                "usage": attempts[-1]["usage"],
            }
        with log_lock:
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(log, ensure_ascii=False) + "\n")
            print(json.dumps(log, ensure_ascii=False), flush=True)
        return log

    workers = max(1, int(args.workers))
    results = []
    if workers == 1:
        for c in cases:
            results.append(process_case(c))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(process_case, c) for c in cases]
            for fut in as_completed(futs):
                results.append(fut.result())

    ok_n = sum(1 for r in results if r["status"] in {"ok", "skipped_existing"})
    fail_n = len(results) - ok_n
    print(f"inference finished: total={len(results)} ok_or_skipped={ok_n} failed={fail_n}")
    if fail_n > 0:
        sys.exit(3)


if __name__ == "__main__":
    main()
