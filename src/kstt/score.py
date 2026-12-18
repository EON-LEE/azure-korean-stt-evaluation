"""Normalization, character edit distance, corpus rates and bootstrap statistics.

sCER:   NFC, lowercase, every Unicode P*/S* character removed (replaced by a space so it still
        separates tokens), then all whitespace removed.
sCER-L: the same, but whole-token fillers (어 음 아 으 흠) are dropped from reference and hypothesis
        before the whitespace is removed.
"""

from __future__ import annotations

import unicodedata

import numpy as np

FILLERS = frozenset({"어", "음", "아", "으", "흠"})
N_BOOT = 2000
SEED = 20261207


def normalize(text: str, lenient: bool = False) -> str:
    t = unicodedata.normalize("NFC", text).lower()
    t = "".join(" " if unicodedata.category(ch)[0] in "PS" else ch for ch in t)
    tokens = t.split()
    if lenient:
        tokens = [w for w in tokens if w not in FILLERS]
    return "".join(tokens)


def edit_distance(ref: str, hyp: str) -> int:
    """Levenshtein distance (substitutions + deletions + insertions)."""
    if not ref or not hyp:
        return len(ref) + len(hyp)
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1]


def corpus_rate(edits, ref_lens) -> float:
    total = sum(ref_lens)
    return sum(edits) / total if total else float("nan")


def _indices(n: int) -> np.ndarray:
    return np.random.default_rng(SEED).integers(0, n, size=(N_BOOT, n))


def bootstrap_ci(edits, ref_lens) -> tuple[float, float]:
    """95% percentile CI of the corpus rate, resampling utterances."""
    e, r = np.asarray(edits, float), np.asarray(ref_lens, float)
    idx = _indices(len(e))
    rates = e[idx].sum(axis=1) / np.maximum(r[idx].sum(axis=1), 1)
    lo, hi = np.quantile(rates, [0.025, 0.975])
    return float(lo), float(hi)


def paired_bootstrap(edits_base, edits_other, ref_lens) -> dict:
    """Corpus-rate difference other - base on the same utterances, with 95% CI and two-sided p."""
    a, b, r = (np.asarray(x, float) for x in (edits_base, edits_other, ref_lens))
    idx = _indices(len(a))
    deltas = (b[idx].sum(axis=1) - a[idx].sum(axis=1)) / np.maximum(r[idx].sum(axis=1), 1)
    lo, hi = np.quantile(deltas, [0.025, 0.975])
    p = min(1.0, 2 * min((deltas <= 0).mean(), (deltas >= 0).mean()))
    return {"delta": float((b.sum() - a.sum()) / r.sum()), "lo": float(lo), "hi": float(hi), "p": float(p),
            "n": int(len(a))}


def percentile(values, q: float) -> float | None:
    vals = [v for v in values if v is not None]
    return float(np.percentile(vals, q)) if vals else None
