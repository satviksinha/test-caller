"""Stored calls: list them, describe one for the viewer, and start a new test call."""

import asyncio
import json
import time

from app import audio, store
from app.selftest import AGENT, CALLER, run_selftest

ROOT = store.ROOT
running: dict[str, dict] = {}


def list_calls() -> list[dict]:
    calls = [{"id": cid, "status": state["status"], "started": state["started"]} for cid, state in running.items()]
    for call_id, saved in store.all_calls().items():
        if call_id not in running:
            calls.append({"id": call_id, "status": "done", "started": saved})
    return sorted(calls, key=lambda c: c["started"], reverse=True)


def _merge(lines: list[dict]) -> list[dict]:
    """Join the word-by-word transcript fragments into one line per turn."""
    turns: list[dict] = []
    for line in lines:
        if "event" in line:
            turns.append(dict(line))
        elif turns and turns[-1].get("who") == line["who"] and "text" in turns[-1]:
            turns[-1]["text"] += line["text"]
        else:
            turns.append(dict(line))
    return turns


def describe(call_id: str) -> dict:
    folder = ROOT / call_id
    state = running.get(call_id)
    if state and state["status"] != "done":
        return {
            "id": call_id, "status": state["status"], "error": state.get("error"),
            "elapsed": round(time.time() - state["started"], 1), "limit": state["seconds"],
            "transcript": _merge(state["lines"]), "caller_brief": CALLER, "agent_brief": AGENT,
        }
    if not store.fetch(call_id):
        raise FileNotFoundError(call_id)
    spoke_rate, spoke = audio.load(folder / "caller-spoke.wav")
    heard_rate, heard = audio.load(folder / "caller-heard.wav")
    mixed = folder / "both.wav"
    if not mixed.exists():
        audio.mix_stereo(folder / "caller-spoke.wav", folder / "caller-heard.wav", mixed)
    return {
        "id": call_id, "status": "done", "seconds": round(len(spoke) / spoke_rate, 1),
        "caller_spans": audio.speech_spans(spoke, spoke_rate),
        "agent_spans": audio.speech_spans(heard, heard_rate),
        "transcript": _merge(json.loads((folder / "caller-transcript.json").read_text())),
        "caller_brief": CALLER, "agent_brief": AGENT,
    }


def busy() -> bool:
    return any(state["status"] == "running" for state in running.values())


def start_selftest(seconds: float = 40) -> str:
    call_id = f"selftest-{int(time.time())}"
    state = {"status": "running", "started": time.time(), "seconds": seconds, "lines": []}
    running[call_id] = state

    async def go() -> None:
        try:
            folder = ROOT / call_id
            await run_selftest(call_id, folder, seconds, live_lines=state["lines"])
            audio.mix_stereo(folder / "caller-spoke.wav", folder / "caller-heard.wav", folder / "both.wav")
            await asyncio.to_thread(store.upload, call_id)
            state["status"] = "done"
        except Exception as exc:  # shown in the page so a failed call is not silent
            state["status"], state["error"] = "failed", f"{type(exc).__name__}: {exc}"

    state["task"] = asyncio.create_task(go())
    return call_id
