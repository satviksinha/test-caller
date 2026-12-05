"""After a call, Gemini listens to the recording and marks what the numbers cannot show.

Timing comes from the scorer. Gemini is asked which turn a fault happened in,
and the turn's measured time is used, so a model's loose sense of time never
decides where a finding sits.
"""

import io
import json
import wave
from pathlib import Path

import numpy as np
from google import genai
from google.genai import types
from pydantic import BaseModel

from app import audio

LISTEN_MODEL = "gemini-4-hydrogen"
RATE = 16000

KINDS = "misheard, ignored_information, repeated_question, wrong_answer, confusing, broke_its_rules, tone, off_task, other"


class Fault(BaseModel):
    turn: int
    kind: str
    severity: str
    title: str
    detail: str
    quote: str


class Heard(BaseModel):
    summary: str
    did_well: list[str]
    faults: list[Fault]


def _mono_wav(folder: Path) -> bytes:
    """Both sides in one mono file, so the model hears the call as it happened."""
    s_rate, spoke = audio.load(folder / "caller-spoke.wav")
    h_rate, heard = audio.load(folder / "caller-heard.wav")
    spoke, heard = audio.resample(spoke, s_rate, RATE), audio.resample(heard, h_rate, RATE)
    n = max(len(spoke), len(heard))
    mix = np.zeros(n, dtype=np.int32)
    mix[: len(spoke)] += spoke
    mix[: len(heard)] += heard
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(np.clip(mix, -32768, 32767).astype(np.int16).tobytes())
    return buf.getvalue()


def _prompt(turns: list[dict], transcript: list[dict], caller_brief: str, agent_brief: str | None) -> str:
    turn_lines = "\n".join(f"T{t['n']}  {t['who']:6s}  {t['start']:6.1f}s to {t['end']:6.1f}s" for t in turns)
    said = "\n".join(
        f"{'CALLER' if t['who'] == 'caller' else 'AGENT'}: {t['text']}" for t in transcript if t.get("text")
    )
    agent_part = f"\nThe agent's own instructions were:\n{agent_brief}\n" if agent_brief else ""
    return f"""This is a recording of a test call to a voice agent. A test caller phoned the agent to see how it copes. You are reviewing the AGENT, not the caller.

The caller was told to behave like this:
{caller_brief}
{agent_part}
Who spoke when, measured from the audio. Use these turn numbers:
{turn_lines}

A rough machine transcript. It may contain errors, so trust what you hear over this text:
{said}

Listen to the recording and list the agent's faults: moments where a real user would be let down. Look for the agent mishearing the caller, ignoring or forgetting something the caller already said, asking again for something it was given, answering wrongly or confusingly, breaking its own instructions, a tone that does not fit the caller, or drifting off the task. Do not report reply delays or people talking at the same time, because those are measured separately. Do not report faults of the caller. The caller is a test voice that cannot see anything the agent shows on a screen, so if the two disagree about what a picture or page contains, do not count that against the agent. Do not invent faults: if the agent did fine, return an empty list.

For each fault give:
- turn: the number of the AGENT turn where it happens
- kind: one of {KINDS}
- severity: high, medium or low
- title: under ten words, plain language
- detail: one or two sentences on what happened and why it matters to a user
- quote: the agent's words at that moment, as you hear them

Also give a two-sentence summary of how the agent did, and up to three short things it did well."""


def listen(folder: Path, turns: list[dict], transcript: list[dict], caller_brief: str, agent_brief: str | None, api_key: str) -> dict:
    client = genai.Client(api_key=api_key)
    seen = folder / "seen.jpg"
    picture = [types.Part.from_bytes(data=seen.read_bytes(), mime_type="image/jpeg")] if seen.exists() else []
    note = "\n\nThe attached picture is what the agent was showing on screen during the call. The caller could see it too." if picture else ""
    response = client.models.generate_content(
        model=LISTEN_MODEL,
        contents=[
            types.Part.from_bytes(data=_mono_wav(folder), mime_type="audio/wav"),
            *picture,
            _prompt(turns, transcript, caller_brief, agent_brief) + note,
        ],
        config=types.GenerateContentConfig(response_mime_type="application/json", response_schema=Heard),
    )
    heard = Heard.model_validate(json.loads(response.text))
    by_number = {t["n"]: t for t in turns}
    findings = []
    for fault in heard.faults:
        turn = by_number.get(fault.turn)
        if turn is None:  # a turn number we never gave it: drop it, do not guess a time
            continue
        findings.append({
            "source": "gemini", "kind": fault.kind, "severity": fault.severity if fault.severity in ("high", "medium", "low") else "medium",
            "start": turn["start"], "end": turn["end"], "turn": fault.turn, "on_agent_turn": turn["who"] == "agent",
            "title": fault.title, "detail": fault.detail, "quote": fault.quote,
        })
    return {"summary": heard.summary, "did_well": heard.did_well[:3], "findings": findings, "model": LISTEN_MODEL}
