"""Stored calls: list them, describe one for the viewer, and start a new test call."""

import asyncio
import json
import time

import os

from app import audio, join, listener, scorer, store
from app.caller import run_call
from app.manners import MANNERS, describe_all
from app.selftest import AGENT, CALLER, run_selftest

DEFAULT_BRIEF = CALLER

ROOT = store.ROOT
running: dict[str, dict] = {}
queue: list[dict] = []  # calls waiting their turn, in order


def _headline(call_id: str) -> dict:
    """What the call list shows for a finished call."""
    meta = store.read_json(call_id, "meta.json") or {
        "target": "Demo clinic agent" if call_id.startswith("selftest") else "Your agent"
    }
    report = store.read_json(call_id, "report.json")
    line = {
        "target": meta["target"],
        "caller": meta.get("caller") or ("Impatient patient" if call_id.startswith("selftest") else "Custom caller"),
        "manner": meta.get("manner"),
    }
    if report:
        numbers = report["numbers"]
        line.update(findings=len(report["findings"]), worst=numbers["reply_delay_worst"], seconds=numbers["call_seconds"])
    return line


KINDS = {
    "slow_reply": "Slow to reply", "kept_talking": "Kept talking after being cut in on", "talked_over": "Talked over the caller",
    "dead_air": "Long silences", "misheard": "Misheard the caller", "ignored_information": "Ignored what the caller said",
    "repeated_question": "Asked again for something it was given", "wrong_answer": "Wrong answers", "confusing": "Confusing replies",
    "broke_its_rules": "Broke its own rules", "tone": "Tone did not fit the caller", "off_task": "Drifted off the task", "other": "Other",
}
RANK = {"high": 0, "medium": 1, "low": 2}


def agent_summary(target: str) -> dict:
    """Every finished call to one agent, its findings pooled and grouped by what went wrong."""
    runs, findings = [], []
    for call_id, saved in store.all_calls().items():
        if _headline(call_id)["target"] != target:
            continue
        meta = store.read_json(call_id, "meta.json") or {}
        report = store.read_json(call_id, "report.json")
        caller = meta.get("caller") or ("Impatient patient" if call_id.startswith("selftest") else "Custom caller")
        run = {"id": call_id, "started": saved, "caller": caller, "manner": meta.get("manner"), "report": bool(report)}
        if report:
            n = report["numbers"]
            run.update(findings=len(report["findings"]), summary=report.get("summary"), seconds=n["call_seconds"],
                       median=n["reply_delay_median"], worst=n["reply_delay_worst"], first_word=n["first_word"],
                       talk_over=n["talk_over_count"], talk_over_seconds=n["talk_over_seconds"])
            for f in report["findings"]:
                findings.append({**f, "call_id": call_id, "caller": caller, "manner": meta.get("manner"), "started": saved})
        runs.append(run)
    runs.sort(key=lambda r: r["started"], reverse=True)
    scored = [r for r in runs if r["report"]]

    def middle(values):
        values = sorted(v for v in values if v is not None)
        return values[len(values) // 2] if values else None

    patterns: dict[str, dict] = {}
    for f in findings:
        p = patterns.setdefault(f["kind"], {"kind": f["kind"], "label": KINDS.get(f["kind"], f["kind"].replace("_", " ").capitalize()),
                                            "source": f["source"], "count": 0, "calls": set(), "severity": "low"})
        p["count"] += 1
        p["calls"].add(f["call_id"])
        if RANK.get(f["severity"], 1) < RANK[p["severity"]]:
            p["severity"] = f["severity"]
    grouped = sorted(patterns.values(), key=lambda p: (-len(p["calls"]), RANK[p["severity"]], -p["count"]))
    for p in grouped:
        p["calls"] = len(p["calls"])
    findings.sort(key=lambda f: (RANK.get(f["severity"], 1), -f["started"], f["start"]))
    return {
        "target": target, "runs": runs, "findings": findings, "patterns": grouped,
        "numbers": {
            "calls": len(runs), "reported": len(scored), "findings": len(findings),
            "reply_delay_median": middle(r["median"] for r in scored),
            "reply_delay_worst": max((r["worst"] for r in scored if r["worst"] is not None), default=None),
            "first_word": middle(r["first_word"] for r in scored),
            "talk_over_count": sum(r["talk_over"] for r in scored),
            "talk_over_seconds": round(sum(r["talk_over_seconds"] for r in scored), 1),
            "minutes": round(sum(r["seconds"] for r in scored) / 60, 1),
        },
    }


def ask_agent(target: str, question: str, api_key: str) -> dict:
    from app import search

    ids, labels = [], {}
    for call_id in store.all_calls():
        head = _headline(call_id)
        if head["target"] == target and head.get("findings") is not None:
            ids.append(call_id)
            labels[call_id] = {"caller": head["caller"], "manner": head.get("manner")}
    return search.ask(ids, labels, question, api_key)


def list_calls() -> list[dict]:
    calls = [
        {
            "id": cid, "status": state["status"], "started": state["started"], "limit": state["seconds"],
            "target": state["meta"]["target"], "caller": state["meta"].get("caller") or "Custom caller", "manner": state["meta"].get("manner"),
        }
        for cid, state in running.items()
        if state["status"] != "done"
    ]
    calls += [
        {"id": f"queued-{i}", "status": "queued", "started": time.time() + 1 + i, "target": job["target"], "caller": job["caller"], "manner": job["manner"]}
        for i, job in enumerate(queue)
    ]
    live = {c["id"] for c in calls}
    for call_id, saved in store.all_calls().items():
        if call_id not in live:
            calls.append({"id": call_id, "status": "done", "started": saved, **_headline(call_id)})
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
    if state and state["status"] in ("running", "failed"):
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
        "id": call_id, "status": "scoring" if state and state["status"] == "scoring" else "done",
        "seconds": round(len(spoke) / spoke_rate, 1),
        "caller_spans": audio.speech_spans(spoke, spoke_rate),
        "agent_spans": audio.speech_spans(heard, heard_rate),
        "transcript": _merge(json.loads((folder / "caller-transcript.json").read_text())),
        "report": json.loads((folder / "report.json").read_text()) if (folder / "report.json").exists() else None,
        **_meta(folder),
    }


def build_report(call_id: str) -> dict:
    """Measure the call, then have Gemini listen to it. Saved next to the recording."""
    d = describe(call_id)
    folder = ROOT / call_id
    report = scorer.score(d["caller_spans"], d["agent_spans"], d["seconds"])
    try:
        heard = listener.listen(folder, report["turns"], d["transcript"], d["caller_brief"], d.get("agent_brief"), os.environ["GEMINI_API_KEY"])
        report["findings"] += heard["findings"]
        report["summary"], report["did_well"], report["listen_model"] = heard["summary"], heard["did_well"], heard["model"]
    except Exception as exc:  # the measured half still stands if the listening pass fails
        report["listen_error"] = f"{type(exc).__name__}: {exc}"[:300]
    report["findings"].sort(key=lambda f: f["start"])
    (folder / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    store.upload(call_id)
    return report


def _meta(folder) -> dict:
    path = folder / "meta.json"
    if path.exists():
        meta = json.loads(path.read_text())
        meta.setdefault("caller", "Impatient patient" if folder.name.startswith("selftest") else "Custom caller")
        return meta
    return {"target": "Demo clinic agent", "caller": "Impatient patient", "caller_brief": CALLER, "agent_brief": AGENT}  # calls saved before meta existed


def _finish(call_id: str, state: dict) -> None:
    try:
        build_report(call_id)
    finally:
        store.upload(call_id)
        state["status"] = "done"


def _active() -> bool:
    return any(state["status"] in ("running", "scoring") for state in running.values())


def busy() -> bool:
    return _active() or bool(queue)


async def start_batch(
    callers: list[dict], seconds: float, api_key: str, *, demo: bool, name: str = "", url: str = "",
    tokens: list[str] | None = None, endpoint: str = "", auth: str = "", agent_brief: str = "", sees: bytes | None = None,
) -> str:
    """Run several callers one after another. The first starts now, the rest wait their turn.

    Each call to the user's own agent needs its own session. With a session endpoint the
    caller asks for one as its turn comes. Without, it needs one pasted token per call.
    """
    jobs = []
    for i, c in enumerate(callers):
        manner = MANNERS.get(c["manner"], MANNERS["plain"])

        async def start(c=c, i=i) -> str:
            if demo:
                return start_selftest(seconds, c["brief"], c["name"], c["manner"])
            seat_url, token = await asyncio.to_thread(join.fetch_seat, endpoint, auth, url) if endpoint else (url, tokens[i])
            return start_call(seat_url, token, c["brief"], seconds, api_key, name, c["name"], c["manner"], agent_brief, sees)

        jobs.append({"target": "Demo clinic agent" if demo else name or "Your agent", "caller": c["name"], "manner": manner.label, "start": start})
    first, *rest = jobs
    call_id = await first["start"]()
    queue.extend(rest)
    if rest:
        running[call_id]["drain"] = asyncio.create_task(_drain())
    return call_id


async def _drain() -> None:
    """Start each waiting call once the one before it has finished and has its report."""
    while queue:
        await asyncio.sleep(1)
        if _active():
            continue
        job = queue[0]  # stays in the queue while its seat is fetched, so the app never looks idle between calls
        try:
            await job["start"]()
        except Exception as exc:  # one caller failing to start should not strand the rest, and should be seen
            running[f"call-{int(time.time())}"] = {
                "status": "failed", "started": time.time(), "seconds": 0, "lines": [], "error": f"Could not start: {exc}"[:300],
                "meta": {"target": job["target"], "caller": job["caller"], "manner": job["manner"]},
            }
        finally:
            queue.pop(0)


def _start(call_id: str, seconds: float, meta: dict, make_call, sees: bytes | None = None) -> str:
    state = {"status": "running", "started": time.time(), "seconds": seconds, "lines": [], "meta": meta, "listeners": set()}
    running[call_id] = state

    def feed(chunk: bytes | None) -> None:
        """Hand the call's sound to whoever is listening live. A slow listener misses a piece, the call never waits."""
        for q in list(state["listeners"]):
            try:
                q.put_nowait(chunk)
            except asyncio.QueueFull:
                pass

    async def go() -> None:
        try:
            folder = ROOT / call_id
            if sees:
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "seen.jpg").write_bytes(sees)
            try:
                await make_call(folder, state["lines"], feed)
            finally:
                feed(None)  # tells live listeners the call is over
            (folder / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
            audio.mix_stereo(folder / "caller-spoke.wav", folder / "caller-heard.wav", folder / "both.wav")
            state["status"] = "scoring"
            await asyncio.to_thread(_finish, call_id, state)
        except Exception as exc:  # shown in the page so a failed call is not silent
            state["status"], state["error"] = "failed", f"{type(exc).__name__}: {exc}"

    state["task"] = asyncio.create_task(go())
    return call_id


def start_selftest(seconds: float = 40, brief: str = "", caller: str = "", manner_key: str = "plain") -> str:
    call_id = f"selftest-{int(time.time())}"
    brief = brief or CALLER
    manner = MANNERS.get(manner_key, MANNERS["plain"])
    meta = {
        "target": "Demo clinic agent", "caller": caller or "Impatient patient", "caller_brief": brief, "agent_brief": AGENT,
        "manner": manner.label, "manner_what": manner.what,
    }
    return _start(
        call_id, seconds, meta,
        lambda folder, lines, feed: run_selftest(call_id, folder, seconds, live_lines=lines, caller_brief=brief, manner=manner, on_audio=feed),
    )


def start_call(
    url: str, token: str, brief: str, seconds: float, api_key: str, name: str = "", caller: str = "", manner_key: str = "plain",
    agent_brief: str = "", sees: bytes | None = None,
) -> str:
    """Call an agent the user pointed us at. The token decides which room, and nothing else is reachable."""
    call_id = f"call-{int(time.time())}"
    manner = MANNERS.get(manner_key, MANNERS["plain"])
    meta = {
        "target": name or "Your agent", "caller": caller or "Custom caller", "caller_brief": brief, "agent_brief": agent_brief or None,
        "manner": manner.label, "manner_what": manner.what, "sees": bool(sees),
    }
    return _start(
        call_id, seconds, meta,
        lambda folder, lines, feed: run_call(
            api_key=api_key, instructions=brief, out_dir=folder, url=url, token=token,
            max_seconds=seconds, voice="Puck", live_lines=lines, manner=manner, sees=sees, on_audio=feed,
        ),
        sees,
    )
