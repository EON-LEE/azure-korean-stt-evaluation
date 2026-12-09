"""reports/<run_id>/report.md (batch and streaming tables) and per_utterance.csv."""

from __future__ import annotations

import csv
import datetime
from pathlib import Path

from . import data
from .run import load_routes
from .score import bootstrap_ci, corpus_rate, edit_distance, normalize, paired_bootstrap, percentile

FIELDS = ("at", "request_s", "connect_s", "first_partial_s", "final_s", "partials", "commit_s",
          "final_after_commit_s")
LATENCY = {"batch": [("request_s", 50), ("request_s", 90)],
           "stream": [("connect_s", 50), ("first_partial_s", 50), ("first_partial_s", 90),
                      ("final_s", 50), ("final_s", 90), ("partials", 50)]}
TRACKS = {"batch": "Batch track (file in, text out)",
          "stream": "Streaming track (1x real time, 20 ms chunks, then silence)"}
SPLITS = ("all", "eval_clean", "eval_other")


def score_rows(routes: dict[str, dict], manifest: list[dict], run_dir: Path) -> list[dict]:
    """One row per (route, utterance) that has a result. Failed utterances score as empty output."""
    refs = {u["id"]: (normalize(u["ref"]), normalize(u["ref"], lenient=True)) for u in manifest}
    rows = []
    for name, route in routes.items():
        latest = {r["id"]: r for r in data.read_jsonl(run_dir / f"{name}.jsonl")}  # last line wins
        for u in manifest:
            rec = latest.get(u["id"])
            if rec is None:
                continue
            hyp = rec["text"]  # "" for failed utterances
            ref_s, ref_l = refs[u["id"]]
            hyp_s, hyp_l = normalize(hyp), normalize(hyp, lenient=True)
            rows.append({"route": name, "track": route["track"], "id": u["id"], "split": u["split"],
                         "status": rec["status"],
                         "scer_edits": edit_distance(ref_s, hyp_s), "scer_chars": len(ref_s),
                         "scerl_edits": edit_distance(ref_l, hyp_l), "scerl_chars": len(ref_l),
                         **{k: rec.get(k) for k in FIELDS},
                         "ref": u["ref"], "hyp": hyp, "error": rec.get("error", "")})
    return rows


def _pct(x: float) -> str:
    return f"{100 * x:.2f}"


def _sec(x: float | None) -> str:
    return "-" if x is None else f"{x:.2f}"


def accuracy_table(rows: list[dict], names: list[str], baseline: str | None, split: str) -> list[str]:
    def pick(name):
        return [r for r in rows if r["route"] == name and split in ("all", r["split"])]

    base = {r["id"]: r for r in pick(baseline)} if baseline else {}
    out = ["| Route | n | failed | empty | sCER % [95% CI] | Δ sCER pp [95% CI], p | "
           "sCER-L % [95% CI] | Δ sCER-L pp [95% CI], p |",
           "|---|---:|---:|---:|---|---|---|---|"]
    for name in names:
        rs = pick(name)
        if not rs:
            out.append(f"| {name} | 0 | | | not run | | | |")
            continue
        cells = [name, str(len(rs)), str(sum(r["status"] == "failed" for r in rs)),
                 str(sum(r["status"] == "empty" for r in rs))]
        for m in ("scer", "scerl"):
            e, c = [r[f"{m}_edits"] for r in rs], [r[f"{m}_chars"] for r in rs]
            lo, hi = bootstrap_ci(e, c)
            cells.append(f"{_pct(corpus_rate(e, c))} [{_pct(lo)}, {_pct(hi)}]")
            pairs = [(base[r["id"]], r) for r in rs if r["id"] in base]
            if name == baseline:
                cells.append("baseline")
            elif not pairs:
                cells.append("-")
            else:
                d = paired_bootstrap([a[f"{m}_edits"] for a, _ in pairs], [b[f"{m}_edits"] for _, b in pairs],
                                     [a[f"{m}_chars"] for a, _ in pairs])
                cells.append(f"{100 * d['delta']:+.2f} [{100 * d['lo']:+.2f}, {100 * d['hi']:+.2f}], "
                             f"{'p<0.001' if d['p'] < 0.001 else f'p={d['p']:.3f}'} (n={d['n']})")
        out.append("| " + " | ".join(cells) + " |")
    return out


def latency_table(rows: list[dict], names: list[str], track: str) -> list[str]:
    cols = LATENCY[track]
    out = ["| Route | n scored | " + " | ".join(f"{key} p{q}" for key, q in cols) + " |",
           "|---|" + "---:|" * (len(cols) + 1)]
    for name in names:
        rs = [r for r in rows if r["route"] == name and r["status"] != "failed"]
        out.append(f"| {name} | {len(rs)} | "
                   + " | ".join(_sec(percentile([r[key] for r in rs], q)) for key, q in cols) + " |")
    return out


def endpointing(route: dict, rows: list[dict]) -> str:
    """The routes.yaml label. For commit routes, rows without commit_s come from the old protocol (commit right
    after the clip, run `main`), so the label follows the rows and flags a run that mixes both."""
    label = route.get("endpointing", "-")
    rs = [r for r in rows if r["route"] == route["name"] and r["status"] != "failed"]
    old = sum(r["commit_s"] is None for r in rs)
    if "commit_after_silence_s" not in route or not old:
        return label
    return "client commit at clip end" if old == len(rs) else f"MIXED: {old} of {len(rs)} rows committed at clip end"


def header(run_id: str, manifest: list[dict], rows: list[dict], routes: dict[str, dict]) -> list[str]:
    scored = {r["id"] for r in rows}
    used = [u for u in manifest if u["id"] in scored]  # the utterances in the tables, not the whole manifest
    per_split = ", ".join(f"{sum(u['split'] == s for u in used)} {s}" for s in data.SOURCES)
    minutes = sum(u["duration_s"] for u in used) / 60
    sources = ", ".join(f"`{repo}@{rev[:10]}`" for repo, rev in data.SOURCES.values())
    lines = [
        f"# Korean STT comparison: run `{run_id}`", "",
        f"Generated {datetime.date.today().isoformat()}. Method: [experiment plan](../../docs/redesign/README.md).", "",
        f"- Data: {per_split} utterances with results ({minutes:.1f} min of audio) from the seeded KsponSpeech "
        f"eval sample ({sources}, seed `{data.SEED}`). References: the HF `text` field (cleaned colloquial Korean).",
        "- sCER: NFC, lowercase, Unicode P*/S* and all whitespace removed; corpus rate = sum of edits / sum of "
        "reference characters. sCER-L also drops the whole-token fillers 어 음 아 으 흠 on both sides. Failed "
        "utterances count as empty output. 95% CI: utterance bootstrap. Δ: paired bootstrap against the track "
        "baseline on the same utterances (negative = fewer errors).",
        "- Streaming: connect_s = setup before the first audio chunk; first_partial_s = first text event - first "
        "audio chunk; final_s = last final text - last clip chunk sent. Service endpointing routes get 1.5 s of "
        "silence after the clip. 'client commit after 0.5 s silence' routes have no server VAD; the client sends "
        "0.5 s of silence, commits, and sends no more audio ('client commit at clip end': the older protocol, "
        "commit right after the clip). Routes are not ranked across tracks.", "",
        "## Routes", "",
        "| Route | Track | Model | API | Region | Endpointing |",
        "|---|---|---|---|---|---|",
    ]
    for name, r in routes.items():
        lines.append(f"| {name} | {r['track']} | {r.get('model', '')} | {r.get('api', '')} | {r.get('region', '')} | "
                     f"{endpointing(r, rows)} |")
    return lines


def build(routes_path: Path, manifest_path: Path, run_dir: Path, out_dir: Path) -> Path:
    routes = load_routes(routes_path)
    manifest = data.load_manifest(manifest_path)
    rows = score_rows(routes, manifest, run_dir)

    lines = header(run_dir.name, manifest, rows, routes)
    for track, title in TRACKS.items():
        names = [n for n, r in routes.items() if r["track"] == track]
        baseline = next((n for n in names if routes[n].get("baseline")), None)
        lines += ["", f"## {title}", "", f"Baseline: `{baseline}`."]
        for split in SPLITS:
            lines += ["", f"### Accuracy, {split}", ""] + accuracy_table(rows, names, baseline, split)
        lines += ["", "### Latency (seconds; partials is a count; all splits; failed utterances excluded)", ""]
        lines += latency_table(rows, names, track)

    out_dir.mkdir(parents=True, exist_ok=True)
    report = out_dir / "report.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with open(out_dir / "per_utterance.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["route"])
        writer.writeheader()
        writer.writerows(rows)
    return report
