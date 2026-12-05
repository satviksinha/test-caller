"""Numbers measured from the two recorded tracks. No model is involved here.

Everything is on the caller's clock: when the caller stopped speaking and when
the caller heard the agent. So a reply delay is the wait a real caller would
have sat through, network travel included.
"""

from statistics import median

Span = list[float]  # [start, end] in seconds

MIN_OVERLAP = 0.3  # shorter overlaps are breaths and network jitter
SLOW_REPLY = 2.5
VERY_SLOW_REPLY = 5.0
KEPT_TALKING = 1.5
DEAD_AIR = 8.0  # nobody speaking for this long is worth showing


def build_turns(caller: list[Span], agent: list[Span]) -> list[dict]:
    """Merge each side's spans into turns. A pause inside one reply stays one turn."""
    events = sorted([(a, b, "caller") for a, b in caller] + [(a, b, "agent") for a, b in agent])
    turns: list[dict] = []
    for start, end, who in events:
        if turns and turns[-1]["who"] == who:
            turns[-1]["end"] = max(turns[-1]["end"], end)
        else:
            turns.append({"who": who, "start": start, "end": end})
    for number, turn in enumerate(turns, 1):
        turn["n"] = number
    return turns


def overlaps(caller: list[Span], agent: list[Span]) -> list[dict]:
    """Stretches where both sides were speaking, and who started second."""
    found = []
    for c0, c1 in caller:
        for a0, a1 in agent:
            start, end = max(c0, a0), min(c1, a1)
            if end - start >= MIN_OVERLAP:
                found.append({
                    "start": round(start, 2), "end": round(end, 2), "seconds": round(end - start, 2),
                    "started_second": "agent" if a0 > c0 else "caller",
                })
    return sorted(found, key=lambda o: o["start"])


def score(caller: list[Span], agent: list[Span], seconds: float) -> dict:
    turns = build_turns(caller, agent)
    delays = []
    for prev, nxt in zip(turns, turns[1:]):
        if prev["who"] == "caller" and nxt["who"] == "agent" and nxt["start"] >= prev["end"]:
            delays.append({"after_turn": prev["n"], "at": round(prev["end"], 2), "seconds": round(nxt["start"] - prev["end"], 2)})
    both = overlaps(caller, agent)
    agent_talk = sum(b - a for a, b in agent)
    caller_talk = sum(b - a for a, b in caller)
    worst = max(delays, key=lambda d: d["seconds"]) if delays else None

    findings = []
    for d in delays:
        if d["seconds"] >= SLOW_REPLY:
            findings.append({
                "source": "measured", "kind": "slow_reply",
                "severity": "high" if d["seconds"] >= VERY_SLOW_REPLY else "medium",
                "start": d["at"], "end": round(d["at"] + d["seconds"], 2),
                "title": f"Took {d['seconds']:.1f} s to reply",
                "detail": f"The caller stopped speaking at {d['at']:.1f} s and heard nothing until {d['at'] + d['seconds']:.1f} s.",
            })
    for o in both:
        if o["started_second"] == "caller" and o["seconds"] >= KEPT_TALKING:
            findings.append({
                "source": "measured", "kind": "kept_talking", "severity": "medium",
                "start": o["start"], "end": o["end"],
                "title": f"Kept talking for {o['seconds']:.1f} s after being interrupted",
                "detail": f"The caller started speaking at {o['start']:.1f} s while the agent was mid-sentence. The agent carried on until {o['end']:.1f} s.",
            })
        elif o["started_second"] == "agent":
            findings.append({
                "source": "measured", "kind": "talked_over", "severity": "medium",
                "start": o["start"], "end": o["end"],
                "title": f"Started talking over the caller for {o['seconds']:.1f} s",
                "detail": f"The caller was still speaking when the agent began at {o['start']:.1f} s.",
            })

    # Dead air: the agent finished and then nobody spoke. A person on a real call would wonder if it had dropped.
    quiet = [(a["end"], b["start"]) for a, b in zip(turns, turns[1:]) if a["who"] == "agent"]
    if turns and turns[-1]["who"] == "agent":
        quiet.append((turns[-1]["end"], seconds))
    for start, end in quiet:
        if end - start >= DEAD_AIR:
            findings.append({
                "source": "measured", "kind": "dead_air", "severity": "medium" if end - start >= 2 * DEAD_AIR else "low",
                "start": round(start, 2), "end": round(end, 2),
                "title": f"Nobody spoke for {end - start:.0f} s",
                "detail": f"The agent finished at {start:.1f} s and the line stayed silent until {end:.1f} s. The agent did not check whether the caller was still there.",
            })

    return {
        "turns": [{**t, "start": round(t["start"], 2), "end": round(t["end"], 2)} for t in turns],
        "delays": delays,
        "overlaps": both,
        "numbers": {
            "reply_delay_median": round(median(d["seconds"] for d in delays), 2) if delays else None,
            "reply_delay_worst": worst["seconds"] if worst else None,
            "reply_delay_worst_at": worst["at"] if worst else None,
            "replies_measured": len(delays),
            "first_word": round(agent[0][0], 2) if agent else None,
            "talk_over_count": len(both),
            "talk_over_seconds": round(sum(o["seconds"] for o in both), 2),
            "agent_talk_seconds": round(agent_talk, 1),
            "caller_talk_seconds": round(caller_talk, 1),
            "agent_talk_share": round(agent_talk / (agent_talk + caller_talk), 2) if agent_talk + caller_talk else None,
            "call_seconds": round(seconds, 1),
        },
        "findings": findings,
    }
