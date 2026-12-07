"""Run routes over the manifest. One JSON line per utterance in runs/<run_id>/<route>.jsonl.

Resume: utterances with status ok or empty are skipped; failed ones are tried again and the last
line per utterance wins in the report.
"""

from __future__ import annotations

import asyncio
import datetime
import fnmatch
import json
import os
import re
import time
from collections import Counter
from pathlib import Path

import httpx
import yaml
from websockets.exceptions import ConnectionClosed, InvalidStatus

from . import batch, stream
from .data import load_manifest, read_jsonl

ADAPTERS = {"fast": batch.fast, "aoai_file": batch.aoai_file,
            "speech_sdk": stream.speech_sdk, "realtime": stream.realtime}
RETRY_STATUS = {408, 429, 500, 502, 503, 504}
ATTEMPTS = 5


def load_env(path: Path) -> None:
    """KEY=VALUE lines; variables already set in the environment win."""
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip())


def load_routes(path: Path) -> dict[str, dict]:
    """routes.yaml with ${VAR} replaced from the environment (unset variables stay as they are)."""
    load_env(path.parent / "endpoints.env")
    text = re.sub(r"\$\{(\w+)\}", lambda m: os.environ.get(m.group(1), m.group(0)), path.read_text(encoding="utf-8"))
    return {name: {**r, "name": name} for name, r in yaml.safe_load(text)["routes"].items()}


def select(routes: dict[str, dict], patterns: str) -> list[dict]:
    pats = ["*" if p.strip() == "all" else p.strip() for p in patterns.split(",") if p.strip()]
    chosen = [r for name, r in routes.items() if any(fnmatch.fnmatchcase(name, p) for p in pats)]
    if not chosen:
        raise SystemExit(f"no route matches {patterns!r}; routes: {', '.join(routes)}")
    for r in chosen:
        missing = sorted(set(re.findall(r"\$\{(\w+)\}", json.dumps(r))))
        if missing:
            raise SystemExit(f"{r['name']}: environment variables not set: {', '.join(missing)}")
    return chosen


def retry_wait(exc: Exception, attempt: int) -> float | None:
    """Seconds to wait before the next attempt (2, 4, 8, 16), or None if the error is not worth retrying."""
    if isinstance(exc, (httpx.HTTPStatusError, InvalidStatus)):
        return 2.0 ** attempt if exc.response.status_code in RETRY_STATUS else None
    if isinstance(exc, (httpx.TransportError, ConnectionClosed, OSError, stream.ServiceError)):
        return 2.0 ** attempt  # OSError includes TimeoutError and ConnectionError
    return None


def describe(exc: Exception) -> str:
    message = f"{type(exc).__name__}: {exc}"
    if isinstance(exc, httpx.HTTPStatusError):
        message += " | " + exc.response.text[:800]
    elif isinstance(exc, InvalidStatus):
        message += " | " + (exc.response.body or b"")[:800].decode("utf-8", "replace")
    return message[:1500]


def _stamp() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")


async def attempt(route: dict, utt: dict, client: httpx.AsyncClient) -> dict:
    adapter = ADAPTERS[route["adapter"]]
    base = {"id": utt["id"], "split": utt["split"], "route": route["name"]}
    for n in range(1, ATTEMPTS + 1):
        try:
            out = await adapter(route, utt, client)
            return {**base, "status": "ok" if out["text"] else "empty", "attempts": n, "at": _stamp(), **out}
        except Exception as exc:  # noqa: BLE001 - every failure is recorded, not raised
            wait = retry_wait(exc, n)
            if wait is None or n == ATTEMPTS:
                return {**base, "status": "failed", "attempts": n, "at": _stamp(), "text": "",
                        "error": describe(exc)}
            await asyncio.sleep(wait)
    raise AssertionError("unreachable")


async def run_route(route: dict, utts: list[dict], out: Path, client: httpx.AsyncClient) -> Counter:
    done = {r["id"] for r in read_jsonl(out) if r["status"] != "failed"}
    todo = [u for u in utts if u["id"] not in done]
    print(f"{route['name']}: {len(todo)} to run, {len(done)} already done", flush=True)
    sem = asyncio.Semaphore(int(route.get("concurrency", 4)))
    gap = 60.0 / float(route["rpm"]) if route.get("rpm") else 0.0  # spacing of session starts
    gate = asyncio.Lock()
    next_start = 0.0
    counts: Counter = Counter()

    async def one(utt: dict) -> None:
        nonlocal next_start
        async with sem:
            if gap:
                async with gate:
                    await asyncio.sleep(max(0.0, next_start - time.monotonic()))
                    next_start = time.monotonic() + gap
            rec = await attempt(route, utt, client)
        with open(out, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        counts[rec["status"]] += 1
        n = sum(counts.values())
        if rec["status"] == "failed" or n % 50 == 0 or n == len(todo):
            note = f" last error: {rec['error'][:200]}" if rec["status"] == "failed" else ""
            print(f"{route['name']}: {n}/{len(todo)} {dict(counts)}{note}", flush=True)

    await asyncio.gather(*(one(u) for u in todo))
    return counts


def run(routes_path: Path, manifest_path: Path, runs_dir: Path, run_id: str,
        patterns: str = "*", limit: int | None = None) -> dict[str, Counter]:
    chosen = select(load_routes(routes_path), patterns)
    utts = load_manifest(manifest_path)[:limit]
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    async def main() -> dict[str, Counter]:
        async with httpx.AsyncClient(timeout=httpx.Timeout(120, connect=30)) as client:
            results = await asyncio.gather(*(run_route(r, utts, run_dir / f"{r['name']}.jsonl", client)
                                             for r in chosen))
        return {r["name"]: c for r, c in zip(chosen, results)}

    return asyncio.run(main())
