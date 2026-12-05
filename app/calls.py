"""Stored calls: list them, describe one for the viewer, and start a new test call."""

import asyncio
import json
import time

from app import audio, store
from app.caller import run_call
from app.selftest import AGENT, CALLER, run_selftest

DEFAULT_BRIEF = CALLER

ROOT = store.ROOT
running: dict[str, dict] = {}


def list_calls() -> list[dict]:
    calls = [
        {"id": cid, "status": state["status"], "started": state["started"], "target": state["meta"]["target"]}
        for cid, state in running.items()
    ]
    for call_id, saved in store.all_calls().items():
        if call_id not in running:
            local = ROOT / call_id
            target = _meta(local)["target"] if local.exists() else ("Stand-in clinic agent" if call_id.startswith("selftest") else "Your agent")
            calls.append({"id": call_id, "status": "done", "started": saved, "target": target})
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
            "transcript": _merge(state["lines"]), **state["meta"],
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
        **_meta(folder),
    }


def _meta(folder) -> dict:
    path = folder / "meta.json"
    if path.exists():
        return json.loads(path.read_text())
    return {"target": "Stand-in clinic agent", "caller_brief": CALLER, "agent_brief": AGENT}  # calls saved before meta existed


def busy() -> bool:
    return any(state["status"] == "running" for state in running.values())


def _start(call_id: str, seconds: float, meta: dict, make_call) -> str:
    state = {"status": "running", "started": time.time(), "seconds": seconds, "lines": [], "meta": meta}
    running[call_id] = state

    async def go() -> None:
        try:
            folder = ROOT / call_id
            await make_call(folder, state["lines"])
            (folder / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
            audio.mix_stereo(folder / "caller-spoke.wav", folder / "caller-heard.wav", folder / "both.wav")
            await asyncio.to_thread(store.upload, call_id)
            state["status"] = "done"
        except Exception as exc:  # shown in the page so a failed call is not silent
            state["status"], state["error"] = "failed", f"{type(exc).__name__}: {exc}"

    state["task"] = asyncio.create_task(go())
    return call_id


def start_selftest(seconds: float = 40) -> str:
    call_id = f"selftest-{int(time.time())}"
    meta = {"target": "Stand-in clinic agent", "caller_brief": CALLER, "agent_brief": AGENT}
    return _start(call_id, seconds, meta, lambda folder, lines: run_selftest(call_id, folder, seconds, live_lines=lines))


def start_call(url: str, token: str, brief: str, seconds: float, api_key: str, name: str = "") -> str:
    """Call an agent the user pointed us at. The token decides which room, and nothing else is reachable."""
    call_id = f"call-{int(time.time())}"
    meta = {"target": name or "Your agent", "caller_brief": brief, "agent_brief": None}
    return _start(
        call_id, seconds, meta,
        lambda folder, lines: run_call(
            api_key=api_key, instructions=brief, out_dir=folder, url=url, token=token,
            max_seconds=seconds, voice="Puck", live_lines=lines,
        ),
    )
