"""KsponSpeech eval sets: pinned Hugging Face parquet -> seeded sample -> 16 kHz mono WAVs + manifest.

The sample is the PER_SPLIT utterances with the lowest sha256(SEED + utt_id) in each split.
The source audio is already 16 kHz mono PCM16 WAV, so the bytes are written as they are.
The manifest interleaves the splits in sample order, so `--limit N` gives a balanced probe.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath

import httpx
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

SOURCES = {  # split -> (Hugging Face dataset repo, pinned revision)
    "eval_clean": ("Kyudan/KsponSpeech-eval-clean", "65ac2ed264f5f4020927736e165551a95168e77a"),
    "eval_other": ("Kyudan/KsponSpeech_eval_other", "6e6ec517f71bbc59fe7556e131ac253bf699d145"),
}
SEED = "kstt-lean-1"
PER_SPLIT = 1000
SR = 16000
HF = "https://huggingface.co"


def sample_key(utt_id: str) -> str:
    return hashlib.sha256((SEED + utt_id).encode()).hexdigest()


def utt_id_of(original_audio_path: str) -> str:
    return PurePosixPath(original_audio_path).stem


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Band-limited FFT resampling of a whole (short) clip."""
    if sr_in == sr_out or len(x) == 0:
        return x.astype(np.float32)
    n_out = round(len(x) * sr_out / sr_in)
    spec = np.fft.rfft(x)
    out = np.zeros(n_out // 2 + 1, dtype=complex)
    m = min(len(spec), len(out))
    out[:m] = spec[:m]
    return (np.fft.irfft(out, n_out) * (n_out / len(x))).astype(np.float32)


def read_pcm16(path: str | Path, rate: int = SR) -> bytes:
    """Little-endian PCM16 bytes of a mono WAV at `rate`, without a WAV header."""
    x, sr = sf.read(str(path), dtype="float32")
    x = resample(x, sr, rate)
    return np.clip(np.round(x * 32768.0), -32768, 32767).astype("<i2").tobytes()  # exact at the same rate


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_manifest(path: Path) -> list[dict]:
    rows = read_jsonl(path)
    if not rows:
        raise SystemExit(f"{path} is missing or empty; run `kstt data` first")
    return rows


def download(client: httpx.Client, repo: str, rev: str, cache: Path) -> list[Path]:
    """Download the parquet files of a pinned revision (files already present are kept)."""
    tree = client.get(f"{HF}/api/datasets/{repo}/tree/{rev}", params={"recursive": "true"}).raise_for_status().json()
    paths = []
    for item in sorted(tree, key=lambda f: f["path"]):
        if not item["path"].endswith(".parquet"):
            continue
        dest = cache / repo.replace("/", "__") / item["path"]
        if not dest.exists():
            print(f"downloading {repo}/{item['path']} ({item['size'] / 1e6:.0f} MB)")
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(".part")
            with client.stream("GET", f"{HF}/datasets/{repo}/resolve/{rev}/{item['path']}") as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for block in r.iter_bytes(1 << 20):
                        f.write(block)
            tmp.replace(dest)
        paths.append(dest)
    return paths


def prepare_split(split: str, files: list[Path], data_dir: Path, per_split: int = PER_SPLIT) -> list[dict]:
    refs = {}
    for path in files:
        table = pq.read_table(path, columns=["original_audio_path", "text"])
        refs |= {utt_id_of(o): t.strip()
                 for o, t in zip(table["original_audio_path"].to_pylist(), table["text"].to_pylist())}
    picked = sorted(refs, key=sample_key)[:per_split]
    wanted = set(picked)
    print(f"{split}: {len(refs)} rows, sampling {len(picked)}")

    out_dir = data_dir / "audio" / split
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = {}
    for path in files:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=["original_audio_path", "audio"]):
            for row in batch.to_pylist():
                uid = utt_id_of(row["original_audio_path"])
                if uid in wanted:
                    wav = out_dir / f"{uid}.wav"
                    wav.write_bytes(row["audio"]["bytes"])
                    entries[uid] = {"id": uid, "split": split, "wav": wav.as_posix(),
                                    "duration_s": round(sf.info(str(wav)).frames / SR, 3), "ref": refs[uid]}
    return [entries[u] for u in picked]


def prepare(data_dir: Path = Path("data"), per_split: int = PER_SPLIT) -> Path:
    with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(60, read=300)) as client:
        splits = [prepare_split(split, download(client, repo, rev, data_dir / "hf"), data_dir, per_split)
                  for split, (repo, rev) in SOURCES.items()]
    entries = [e for pair in zip(*splits) for e in pair]  # alternate the splits
    # The default sample keeps the original name; larger samples are supersets (same seed order).
    manifest = data_dir / ("manifest.jsonl" if per_split == PER_SPLIT else f"manifest-{per_split}.jsonl")
    with open(manifest, "w", encoding="utf-8", newline="\n") as f:
        for e in entries:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    hours = sum(e["duration_s"] for e in entries) / 3600
    print(f"wrote {manifest}: {len(entries)} utterances, {hours:.2f} h of audio")
    return manifest
