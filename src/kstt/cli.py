"""Command line: `kstt data`, `kstt run`, `kstt report`. Run from the repository root."""

from __future__ import annotations

import argparse
from pathlib import Path

from .data import prepare
from .report import build
from .run import run

ROUTES = Path("configs/routes.yaml")
MANIFEST = Path("data/manifest.jsonl")
RUNS = Path("runs")
REPORTS = Path("reports")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="kstt", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data", help="download KsponSpeech eval parquet, sample, write WAVs and data/manifest.jsonl")
    d.add_argument("--per-split", type=int, default=1000,
                   help="utterances per split (3000 = all); other sizes write data/manifest-<N>.jsonl")

    r = sub.add_parser("run", help="run routes over the manifest (resumes; failed utterances are retried)")
    r.add_argument("--routes", default="*", help="comma-separated names or patterns, e.g. 'b.*,s.azure' or 'all'")
    r.add_argument("--limit", type=int, help="only the first N manifest entries (splits alternate)")
    r.add_argument("--run-id", default="main")
    r.add_argument("--manifest", type=Path, default=MANIFEST)

    p = sub.add_parser("report", help="write reports/<run_id>/report.md and per_utterance.csv")
    p.add_argument("--run-id", default="main")
    p.add_argument("--manifest", type=Path, default=MANIFEST)

    args = parser.parse_args(argv)
    if args.cmd == "data":
        prepare(Path("data"), args.per_split)
    elif args.cmd == "run":
        run(ROUTES, args.manifest, RUNS, args.run_id, args.routes, args.limit)
    else:
        print(build(ROUTES, args.manifest, RUNS / args.run_id, REPORTS / args.run_id))


if __name__ == "__main__":
    main()
