"""Batch adapters (file in, text out). Each returns {"text", "request_s", "raw"}."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import httpx

from .auth import bearer

FAST_API_VERSION = "2025-10-15"


async def fast(route: dict, utt: dict, client: httpx.AsyncClient) -> dict:
    """Azure Speech fast transcription. The `definition` in routes.yaml selects the model
    (none = Azure default model, enhancedMode task = LLM Speech, enhancedMode model = MAI)."""
    url = f"{route['endpoint'].rstrip('/')}/speechtotext/transcriptions:transcribe?api-version={FAST_API_VERSION}"
    files = {"audio": ("x.wav", Path(utt["wav"]).read_bytes(), "audio/wav"),
             "definition": (None, json.dumps(route["definition"]), "application/json")}
    body, request_s = await _post(client, url, files=files)
    # A 200 without combinedPhrases is a valid empty transcript.
    text = " ".join(p.get("text", "") for p in body.get("combinedPhrases") or [])
    return {"text": text.strip(), "request_s": request_s, "raw": body}


async def aoai_file(route: dict, utt: dict, client: httpx.AsyncClient) -> dict:
    """Azure OpenAI /audio/transcriptions (multipart). Path and form fields come from routes.yaml."""
    url = route["endpoint"].rstrip("/") + route["path"]
    files = {"file": ("x.wav", Path(utt["wav"]).read_bytes(), "audio/wav")}
    body, request_s = await _post(client, url, files=files, data=route.get("form") or {})
    return {"text": (body.get("text") or "").strip(), "request_s": request_s, "raw": body}


async def _post(client: httpx.AsyncClient, url: str, **kwargs) -> tuple[dict, float]:
    headers = await asyncio.to_thread(bearer)
    t0 = time.perf_counter()
    response = await client.post(url, headers=headers, **kwargs)
    request_s = round(time.perf_counter() - t0, 4)
    response.raise_for_status()  # the runner retries 408/429/5xx and records the body of other errors
    return response.json(), request_s
