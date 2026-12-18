"""Streaming adapters. One session per utterance.

Protocol: after the session is ready, the clip is sent at 1x real time in 20 ms chunks, then silence.
Speech SDK routes get 1.5 s of silence and rely on service endpointing. WebSocket routes have no server
VAD: they get `commit_after_silence_s` of silence (route param), then the client commits and sends no
more audio (a client VAD with that silence timeout).

Each adapter returns {"text", "connect_s", "first_partial_s", "final_s", "partials", "raw": {"events"}}:
  connect_s        everything before the first audio chunk (connection and session setup)
  first_partial_s  first event with text - first audio chunk sent
  final_s          last final text - last clip chunk sent
WebSocket routes also return commit_s (commit sent - last clip chunk sent) and final_after_commit_s
(`completed` event - commit sent).
Event times in raw are seconds relative to the first audio chunk.
"""

from __future__ import annotations

import asyncio
import base64
import json
import threading
import time

from .auth import CachedCredential, bearer, get_token
from .data import read_pcm16

CHUNK_MS = 20
SILENCE_S = 1.5
TIMEOUT_S = 30.0  # for session setup, and for the final result after the last chunk
now = time.perf_counter


class ServiceError(RuntimeError):
    """An error reported by the service inside a session. The runner retries it."""


def chunks(pcm: bytes, rate: int, silence_s: float = SILENCE_S) -> tuple[list[bytes], int]:
    """The clip in 20 ms chunks, then silence_s of silence in 20 ms chunks; also the number of clip chunks."""
    step = rate * 2 * CHUNK_MS // 1000
    silence = bytes(int(rate * silence_s) * 2)
    clip = [pcm[i:i + step] for i in range(0, len(pcm), step)]
    return clip + [silence[i:i + step] for i in range(0, len(silence), step)], len(clip)


def _summary(text: str, events: list[dict], t_start: float, t0: float, t_end: float,
             is_partial, is_final, text_of) -> dict:
    """Timing fields from events with absolute times; then rebases event times to t0."""
    finals = [e["t"] for e in events if is_final(e) and text_of(e).strip()]
    last_final = finals[-1] if finals else None
    with_text = [e["t"] for e in events if (is_partial(e) or is_final(e)) and text_of(e).strip()]
    partials = sum(1 for e in events if is_partial(e) and text_of(e).strip()
                   and (last_final is None or e["t"] <= last_final))
    for e in events:
        e["t"] = round(e["t"] - t0, 4)
    return {"text": text.strip(),
            "connect_s": round(t0 - t_start, 4),
            "first_partial_s": round(with_text[0] - t0, 4) if with_text else None,
            "final_s": round(last_final - t_end, 4) if last_final is not None else None,
            "partials": partials,
            "raw": {"events": events}}


# ---------------------------------------------------------------- Speech SDK (s.azure, s.llm-speech, s.azure-transcribe-streaming, s.mai-sdk)

async def speech_sdk(route: dict, utt: dict, client=None) -> dict:
    return await asyncio.to_thread(_speech_sdk, route, utt["wav"])


def _speech_sdk(route: dict, wav: str) -> dict:
    import azure.cognitiveservices.speech as sdk

    parts, n_clip = chunks(read_pcm16(wav, 16000), 16000)
    cfg = sdk.SpeechConfig(token_credential=CachedCredential(), endpoint=route["endpoint"])
    if route.get("sdk_model"):
        cfg.model = route["sdk_model"]  # e.g. azure-transcribe-streaming (Speech SDK >= 1.52)
    extra = {}
    if route.get("post_refinement"):
        # LLM Speech streaming = multilingual post-stream refinement: open-range language detection, no locale.
        cfg.set_property(sdk.PropertyId.SpeechServiceResponse_PostProcessingOption, "PostRefinement")
        extra["auto_detect_source_language_config"] = sdk.languageconfig.AutoDetectSourceLanguageConfig()
    else:
        cfg.speech_recognition_language = route.get("language", "ko-KR")
    stream = sdk.audio.PushAudioInputStream(
        stream_format=sdk.audio.AudioStreamFormat(samples_per_second=16000, bits_per_sample=16, channels=1))
    rec = sdk.SpeechRecognizer(speech_config=cfg, audio_config=sdk.audio.AudioConfig(stream=stream), **extra)
    conn = sdk.Connection.from_recognizer(rec)

    events: list[dict] = []
    errors: list[tuple[str, str]] = []  # (error code, details) of an Error cancellation
    connected, done = threading.Event(), threading.Event()

    def on_result(kind):
        def handler(evt):
            r = evt.result
            e = {"t": now(), "type": kind, "reason": r.reason.name, "text": r.text,
                 "offset": r.offset, "duration": r.duration, "json": r.json}
            if extra and kind == "recognized":
                e["language"] = sdk.AutoDetectSourceLanguageResult(r).language
            events.append(e)
        return handler

    def on_canceled(evt):
        code = evt.error_code.name if evt.error_code is not None else ""
        events.append({"t": now(), "type": "canceled", "reason": evt.reason.name, "error_code": code,
                       "error_details": evt.error_details})
        if evt.reason == sdk.CancellationReason.Error:
            errors.append((code, evt.error_details or ""))
        done.set()

    conn.connected.connect(lambda _evt: connected.set())
    rec.recognizing.connect(on_result("recognizing"))
    rec.recognized.connect(on_result("recognized"))
    rec.canceled.connect(on_canceled)
    rec.session_stopped.connect(lambda _evt: done.set())

    get_token()  # fetch the Entra token before the clock starts, so connect_s is only the connection
    t_start = now()
    try:
        conn.open(True)
        if not connected.wait(TIMEOUT_S):
            raise TimeoutError(f"Speech SDK did not connect within {TIMEOUT_S} s")
        rec.start_continuous_recognition_async().get()
        t0 = t_end = now()
        for i, part in enumerate(parts):
            delay = t0 + i * CHUNK_MS / 1000 - now()
            if delay > 0:
                time.sleep(delay)
            if errors:
                break
            stream.write(part)
            if i == n_clip - 1:
                t_end = now()
        stream.close()
        finished = done.wait(TIMEOUT_S)
    finally:
        rec.stop_continuous_recognition_async().get()
        conn.close()

    if errors:
        raise ServiceError("canceled: {} {}".format(*errors[0]))
    if not finished:
        raise TimeoutError(f"no session end within {TIMEOUT_S} s after the audio")

    def is_final(e: dict) -> bool:
        return e["type"] == "recognized" and e["reason"] == "RecognizedSpeech"  # NoMatch = silence

    text = " ".join(e["text"].strip() for e in events if is_final(e) and e["text"].strip())
    return _summary(text, events, t_start, t0, t_end, lambda e: e["type"] == "recognizing", is_final,
                    lambda e: e.get("text") or "")


# ---------------------------------------------------------------- WebSocket realtime (s.mai-streaming, s.gpt-live)

PFX = "conversation.item.input_audio_transcription."


def _ws_text(ev: dict) -> str:
    return ev.get("delta") or ev.get("intermediate") or ev.get("transcript") or ""


async def _expect(ws, kind: str, events: list[dict]) -> None:
    while True:
        ev = json.loads(await asyncio.wait_for(ws.recv(), TIMEOUT_S))
        ev["t"] = now()
        events.append(ev)
        if ev.get("type") == "error":
            raise ServiceError(json.dumps(ev.get("error"), ensure_ascii=False))
        if ev.get("type") == kind:
            return


async def realtime(route: dict, utt: dict, client=None) -> dict:
    """Realtime transcription session over WebSocket: session.update, append the clip and
    commit_after_silence_s of silence, then one commit and no more audio.
    The final text is the first `...completed` event (one commit, no server VAD)."""
    from websockets.asyncio.client import connect

    rate = int(route["rate"])
    silence_s = float(route.get("commit_after_silence_s", 0))
    parts, n_clip = chunks(await asyncio.to_thread(read_pcm16, utt["wav"], rate), rate, silence_s)
    url = "wss://" + route["endpoint"].split("://", 1)[-1].rstrip("/") + route["path"]
    headers = await asyncio.to_thread(bearer)
    update = {"type": "session.update", "session": {"type": "transcription", "audio": {"input": {
        "format": {"type": "audio/pcm", "rate": rate}, **route["input"]}}}}
    events: list[dict] = []
    final: asyncio.Future = asyncio.get_running_loop().create_future()

    async def reader(ws):
        try:
            async for message in ws:
                ev = json.loads(message)
                ev["t"] = now()
                events.append(ev)
                kind = ev.get("type", "")
                if final.done():
                    continue  # kept in raw only
                if kind == PFX + "completed":
                    final.set_result(ev)
                elif kind in ("error", PFX + "failed"):
                    final.set_exception(ServiceError(json.dumps(ev.get("error"), ensure_ascii=False)))
            raise ConnectionError("connection closed before the final transcript")
        except Exception as exc:  # noqa: BLE001 - hand any reader failure to the waiting sender
            if not final.done():
                final.set_exception(exc)

    t_start = now()
    async with connect(url, additional_headers=headers, max_size=None, open_timeout=TIMEOUT_S) as ws:
        await _expect(ws, "session.created", events)
        await ws.send(json.dumps(update))
        await _expect(ws, "session.updated", events)  # the echo shows which settings were accepted
        task = asyncio.create_task(reader(ws))
        try:
            t0 = t_end = now()
            for i, part in enumerate(parts):
                delay = t0 + i * CHUNK_MS / 1000 - now()
                if delay > 0:
                    await asyncio.sleep(delay)
                if final.done() and final.exception():
                    raise final.exception()
                await ws.send(json.dumps({"type": "input_audio_buffer.append",
                                          "audio": base64.b64encode(part).decode()}))
                if i == n_clip - 1:
                    t_end = now()
            t_commit = now()
            await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
            done_ev = await asyncio.wait_for(final, TIMEOUT_S)
        finally:
            task.cancel()
    timing = {"commit_s": round(t_commit - t_end, 4), "final_after_commit_s": round(done_ev["t"] - t_commit, 4)}
    partial_types = (PFX + "delta", PFX + "intermediate")
    return {**_summary(done_ev.get("transcript") or "", events, t_start, t0, t_end,
                       lambda e: e.get("type") in partial_types, lambda e: e is done_ev, _ws_text), **timing}
