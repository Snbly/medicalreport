#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Connectivity test: send one synthetic image to the configured OpenAI-compatible vLLM endpoint.

No patient data is used. Exits non-zero on HTTP/JSON failure.
"""
from __future__ import annotations

import argparse
import base64
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import requests  # noqa: E402
from api_credentials import API_BASE_URL, API_KEY, API_MODEL  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api-config", default=str(ROOT / "configs" / "models" / "lingshu7b_local.json"))
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--image", default=str(ROOT / "examples" / "api_test.jpg"))
    args = ap.parse_args()

    cfg_path = pathlib.Path(args.api_config)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    base_url = args.base_url or cfg.get("base_url") or API_BASE_URL
    model = args.model or cfg.get("model") or API_MODEL
    key = args.api_key or cfg.get("api_key") or API_KEY

    b64 = base64.b64encode(pathlib.Path(args.image).read_bytes()).decode()
    payload = {
        "model": model,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url",
                 "image_url": {"url": "data:image/jpeg;base64," + b64}},
                {"type": "text", "text": "用一句话描述图片。只输出一句话。"},
            ],
        }],
        "max_tokens": 120,
        "temperature": 0.1,
    }
    if cfg.get("chat_template_kwargs") is not None:
        payload["chat_template_kwargs"] = cfg["chat_template_kwargs"]

    headers = {"Authorization": f"Bearer {key}"} if key else {}
    t0 = time.time()
    r = requests.post(base_url.rstrip("/") + "/chat/completions",
                      headers=headers, json=payload, timeout=180)
    dt = round(time.time() - t0, 2)
    if r.status_code != 200:
        raise SystemExit(f"HTTP {r.status_code}: {r.text[:1000]}")
    data = r.json()
    content = (data.get("choices", [{}])[0].get("message", {}) or {}).get("content") or ""
    print(json.dumps({
        "status": "ok",
        "model": model,
        "base_url": base_url,
        "latency_s": dt,
        "usage": data.get("usage"),
        "content": content,
    }, ensure_ascii=False, indent=2))
    if not content.strip():
        raise SystemExit("empty content returned by model endpoint")


if __name__ == "__main__":
    main()
