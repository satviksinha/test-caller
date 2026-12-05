"""Checks the scorer against tracks where the right answer is known.

Run: uv run python tests/test_scorer.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from app import audio  # noqa: E402
from app.scorer import build_turns, overlaps, score  # noqa: E402

RATE = 16000


def track(seconds: float, speech: list[list[float]]) -> np.ndarray:
    """Silence with a loud tone wherever someone is 'speaking'."""
    out = np.zeros(int(seconds * RATE), dtype=np.int16)
    for a, b in speech:
        n = np.arange(int(a * RATE), int(b * RATE))
        out[n] = (8000 * np.sin(2 * np.pi * 220 * n / RATE)).astype(np.int16)
    return out


def close(x: float, y: float, tol: float = 0.06) -> bool:
    return abs(x - y) <= tol


def test_delay_is_measured_from_audio():
    caller = audio.speech_spans(track(20, [[2.0, 4.0], [10.0, 12.0]]), RATE)
    agent = audio.speech_spans(track(20, [[0.5, 1.5], [5.7, 8.0], [15.2, 17.0]]), RATE)
    s = score(caller, agent, 20)
    assert [round(d["seconds"], 1) for d in s["delays"]] == [1.7, 3.2], s["delays"]
    assert close(s["numbers"]["reply_delay_worst"], 3.2)
    assert close(s["numbers"]["first_word"], 0.5)
    assert [f["kind"] for f in s["findings"]] == ["slow_reply"], s["findings"]


def test_pause_inside_a_reply_is_one_turn():
    turns = build_turns([[2.0, 4.0]], [[5.0, 7.0], [7.8, 9.0]])
    assert [(t["who"], t["start"], t["end"]) for t in turns] == [("caller", 2.0, 4.0), ("agent", 5.0, 9.0)]
    assert len(score([[2.0, 4.0]], [[5.0, 7.0], [7.8, 9.0]], 10)["delays"]) == 1


def test_interrupted_agent_that_keeps_talking():
    # Agent speaks 1-9 s. Caller cuts in at 4 s and speaks until 6 s. Agent never stops.
    s = score([[4.0, 6.0]], [[1.0, 9.0]], 10)
    assert s["numbers"]["talk_over_count"] == 1 and close(s["numbers"]["talk_over_seconds"], 2.0)
    assert s["overlaps"][0]["started_second"] == "caller"
    assert [f["kind"] for f in s["findings"]] == ["kept_talking"]


def test_agent_that_talks_over_the_caller():
    s = score([[1.0, 5.0]], [[3.0, 7.0]], 10)
    assert s["overlaps"][0]["started_second"] == "agent" and close(s["overlaps"][0]["seconds"], 2.0)
    assert [f["kind"] for f in s["findings"]] == ["talked_over"]
    assert s["delays"] == []  # an overlap is not a reply delay


def test_long_silence_after_the_agent_is_reported():
    # Agent asks at 1-4 s, then nothing until the caller speaks at 16 s.
    s = score([[16.0, 18.0]], [[1.0, 4.0], [19.5, 21.0]], 22)
    assert [f["kind"] for f in s["findings"]] == ["dead_air"], s["findings"]
    assert "12 s" in s["findings"][0]["title"]
    # A pause that long while the caller is the one being waited on by nobody is not dead air.
    assert score([[1.0, 2.0]], [[3.0, 4.0], [5.0, 6.0]], 7)["findings"] == []


def test_tiny_overlaps_are_ignored():
    assert overlaps([[1.0, 3.1]], [[3.0, 5.0]]) == []


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("ok  ", t.__name__)
    print(f"{len(tests)} passed")
