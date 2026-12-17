# -*- coding: utf-8 -*-
"""Default connection parameters for local vLLM OpenAI-compatible serving.

No external API keys or external endpoints are stored in this repository.
Override via --api-config configs/models/<profile>.json or environment variables.
"""
from __future__ import annotations

import os

API_BASE_URL = os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8000/v1")
API_MODEL = os.environ.get("VLLM_MODEL", "lingshu-7b")
API_PROVIDER = os.environ.get("VLLM_PROVIDER", "local-vllm")
API_KEY = os.environ.get("OPENAI_API_KEY", "EMPTY")
