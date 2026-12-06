"""The founder's own recording (a Telegram voice note) instead of the synthetic voice.

The engine puts it, encrypted, on a draft release of this repo (drafts are visible only to accounts with
write access) and names the asset in the job; the engine deletes the release once it has the render.
Here it is downloaded with the workflow's GITHUB_TOKEN, decrypted, converted to 24 kHz mono and split
into one piece per beat at the pauses between lines; the decoded audio stays only in the work folder,
which is deleted after the render.
"""

import os
import subprocess
from pathlib import Path

import httpx
import numpy as np
import soundfile as sf

from . import crypto

SR = 24000
FRAME_S = 0.02
MIN_PAUSE_S = 0.25


def fetch(asset_id: int, work: Path, ffmpeg: str) -> tuple[np.ndarray, int]:
    repo, token = os.environ["GITHUB_REPOSITORY"], os.environ["GITHUB_TOKEN"]
    r = httpx.get(f"https://api.github.com/repos/{repo}/releases/assets/{asset_id}", follow_redirects=True, timeout=60,
                  headers={"Authorization": f"Bearer {token}", "Accept": "application/octet-stream"})
    if r.status_code != 200:
        raise RuntimeError(f"recording download: HTTP {r.status_code}")
    src, wav = work / "recording.ogg", work / "recording.wav"
    src.write_bytes(crypto.decrypt(r.content))
    proc = subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(src), "-ar", str(SR), "-ac", "1", str(wav)],
                          capture_output=True, text=True)
    src.unlink()
    if proc.returncode:
        raise RuntimeError(f"recording decode failed: {proc.stderr[-300:]}")
    data, sr = sf.read(wav, dtype="float32")
    wav.unlink()
    return (data if data.ndim == 1 else data.mean(axis=1)), sr


def _frames(data: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
    n = int(FRAME_S * sr)
    k = len(data) // n
    return np.sqrt(np.mean(data[: k * n].reshape(k, n) ** 2, axis=1)), n


def trim(data: np.ndarray, sr: int, keep_s: float = 0.1) -> np.ndarray:
    rms, n = _frames(data, sr)
    if not len(rms):
        return data
    voiced = np.nonzero(rms > max(0.004, 0.08 * np.percentile(rms, 95)))[0]
    if not len(voiced):
        return data
    a = max(0, voiced[0] * n - int(keep_s * sr))
    b = min(len(data), (voiced[-1] + 1) * n + int(keep_s * sr))
    return data[a:b]


def pauses(data: np.ndarray, sr: int) -> list[tuple[float, float]]:
    """(midpoint in seconds, length in seconds) of every pause of MIN_PAUSE_S or more."""
    rms, n = _frames(data, sr)
    quiet = rms < max(0.004, 0.08 * np.percentile(rms, 95)) if len(rms) else rms
    out, start = [], None
    for i, q in enumerate(list(quiet) + [False]):
        if q and start is None:
            start = i
        elif not q and start is not None:
            length = (i - start) * FRAME_S
            if length >= MIN_PAUSE_S:
                out.append(((start + i) / 2 * FRAME_S, length))
            start = None
    return out


def split(data: np.ndarray, sr: int, texts: list[str]) -> list[np.ndarray]:
    """One piece per text. Where each cut should fall is estimated from the texts' lengths; the cut goes
    to the longest pause near there (within 40% of an average beat), else the nearest pause, else the
    estimate itself."""
    data = trim(data, sr)
    total = len(data) / sr
    if len(texts) == 1:
        return [data]
    weights = np.array([max(1, len(t.replace(" ", ""))) for t in texts], dtype=float)
    targets = np.cumsum(weights)[:-1] / weights.sum() * total
    window = 0.4 * total / len(texts)
    found, cuts, prev = pauses(data, sr), [], 0.0
    for k, target in enumerate(targets):
        later = [p for p in found if p[0] > prev + 0.5 and p[0] < total - 0.5 * (len(targets) - k)]
        near = [p for p in later if abs(p[0] - target) <= window]
        if near:
            cut = max(near, key=lambda p: (p[1], -abs(p[0] - target)))[0]
        elif later:
            cut = min(later, key=lambda p: abs(p[0] - target))[0]
            cut = cut if abs(cut - target) <= 2 * window else target
        else:
            cut = target
        cut = max(cut, prev + 0.5)
        cuts.append(cut)
        prev = cut
    bounds = [0] + [int(c * sr) for c in cuts] + [len(data)]
    return [trim(data[a:b], sr, keep_s=0.05) for a, b in zip(bounds, bounds[1:])]
