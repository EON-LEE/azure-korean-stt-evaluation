"""End to end with a fake adapter: run, resume, report. No network."""

import csv
import json

from kstt import report, run

ROUTES = """
routes:
  b.base: {track: batch, baseline: true, adapter: fake, model: fake, region: here}
  b.other: {track: batch, adapter: fake, model: fake, region: here}
  s.base: {track: stream, baseline: true, adapter: fake, endpointing: service endpointing}
"""


def test_run_resume_report(tmp_path, monkeypatch):
    (tmp_path / "routes.yaml").write_text(ROUTES, encoding="utf-8")
    manifest = tmp_path / "manifest.jsonl"
    utts = [{"id": f"u{i}", "split": ["eval_clean", "eval_other"][i % 2], "wav": "unused.wav",
             "duration_s": 1.0, "ref": "안녕하세요, 반갑습니다."} for i in range(4)]
    manifest.write_text("".join(json.dumps(u, ensure_ascii=False) + "\n" for u in utts), encoding="utf-8")
    calls = []

    async def fake(route, utt, client):
        calls.append((route["name"], utt["id"]))
        if route["name"] == "b.other" and utt["id"] == "u3":
            raise ValueError("bad request")  # not retryable -> failed after one attempt
        if route["name"] == "s.base":
            return {"text": "안녕하세요 반갑습니다", "connect_s": 0.2, "first_partial_s": 0.5, "final_s": 0.4,
                    "partials": 3, "raw": {"events": []}}
        text = "안녕하세요 반갑습니다" if route["name"] == "b.base" else "안녕하세요"
        return {"text": text, "request_s": 0.1, "raw": {}}

    monkeypatch.setitem(run.ADAPTERS, "fake", fake)
    counts = run.run(tmp_path / "routes.yaml", manifest, tmp_path / "runs", "t")
    assert counts["b.base"] == {"ok": 4} and counts["b.other"] == {"ok": 3, "failed": 1}
    assert len(calls) == 12

    run.run(tmp_path / "routes.yaml", manifest, tmp_path / "runs", "t", "b.*")
    assert calls[12:] == [("b.other", "u3")]  # resume re-tries only the failure

    out = report.build(tmp_path / "routes.yaml", manifest, tmp_path / "runs" / "t", tmp_path / "rep")
    text = out.read_text(encoding="utf-8")
    assert "| b.base | 4 | 0 | 0 | 0.00 [0.00, 0.00] | baseline |" in text
    assert "| b.other | 4 | 1 | 0 |" in text and "service endpointing" in text
    rows = list(csv.DictReader(open(tmp_path / "rep" / "per_utterance.csv", encoding="utf-8-sig")))
    assert len(rows) == 12
    failed = next(r for r in rows if r["route"] == "b.other" and r["id"] == "u3")
    assert failed["status"] == "failed" and failed["scer_edits"] == failed["scer_chars"] == "10"


def test_commit_route_label_follows_rows():
    route = {"name": "s.c", "endpointing": "client commit after 0.5 s silence", "commit_after_silence_s": 0.5}
    new = {"route": "s.c", "status": "ok", "commit_s": 0.5}
    old = {"route": "s.c", "status": "ok", "commit_s": None}  # run `main`: commit at clip end
    assert report.endpointing(route, [new]) == route["endpointing"]
    assert report.endpointing(route, [old]) == "client commit at clip end"
    assert report.endpointing(route, [new, old]).startswith("MIXED: 1 of 2")
