"""Small audio helpers: load a track, find when someone was speaking, mix two tracks."""

import wave
from pathlib import Path

import numpy as np

FRAMES_PER_SECOND = 50


def load(path: Path) -> tuple[int, np.ndarray]:
    with wave.open(str(path), "rb") as w:
        rate = w.getframerate()
        samples = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return rate, samples


def speech_spans(samples: np.ndarray, rate: int, loudness: float = 300, close_after: float = 0.5) -> list[list[float]]:
    """Stretches of sound as [start, end] seconds. A pause shorter than `close_after` stays inside one span."""
    hop = rate // FRAMES_PER_SECOND
    n = len(samples) // hop
    if n == 0:
        return []
    frames = samples[: n * hop].astype(np.float32).reshape(n, hop)
    loud = np.sqrt((frames**2).mean(axis=1)) > loudness
    spans: list[list[float]] = []
    start, quiet = None, 0
    for i, on in enumerate(loud):
        if on:
            if start is None:
                start = i
            quiet = 0
        elif start is not None:
            quiet += 1
            if quiet > close_after * FRAMES_PER_SECOND:
                spans.append([start / FRAMES_PER_SECOND, (i - quiet + 1) / FRAMES_PER_SECOND])
                start = None
    if start is not None:
        spans.append([start / FRAMES_PER_SECOND, n / FRAMES_PER_SECOND])
    return [[round(a, 2), round(b, 2)] for a, b in spans]


def resample(samples: np.ndarray, rate_from: int, rate_to: int) -> np.ndarray:
    if rate_from == rate_to:
        return samples
    n_out = int(len(samples) * rate_to / rate_from)
    x_out = np.linspace(0, len(samples) - 1, n_out)
    return np.interp(x_out, np.arange(len(samples)), samples).astype(np.int16)


def mix_stereo(left: Path, right: Path, out: Path, rate: int = 16000) -> None:
    """One file with the caller in the left ear and the agent in the right."""
    l_rate, l = load(left)
    r_rate, r = load(right)
    l, r = resample(l, l_rate, rate), resample(r, r_rate, rate)
    n = max(len(l), len(r))
    both = np.zeros((n, 2), dtype=np.int16)
    both[: len(l), 0] = l
    both[: len(r), 1] = r
    with wave.open(str(out), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(both.tobytes())
