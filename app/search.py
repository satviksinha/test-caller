"""Ask about the calls to one agent and get back the moments that show it.

Every turn of every call is cut out as a short clip of both sides and embedded
as audio with `gemini-embedding-2`, so a question is matched against how the
call sounded, not only against a transcript. The closest clips then go to
`gemini-4-hydrogen`, which listens to them and keeps only the ones that answer.
"""

import io
import json
import wave
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from google import genai
from google.genai import types
from pydantic import BaseModel

from app import audio, store

EMBED_MODEL = "gemini-embedding-2"
JUDGE_MODEL = "gemini-4-hydrogen"
DIMENSIONS = 768
RATE = 16000
LONGEST = 15.0  # seconds of audio per clip
SHORTLIST = 8


def _mix(folder) -> np.ndarray:
    s_rate, spoke = audio.load(folder / "caller-spoke.wav")
    h_rate, heard = audio.load(folder / "caller-heard.wav")
    spoke, heard = audio.resample(spoke, s_rate, RATE), audio.resample(heard, h_rate, RATE)
    n = max(len(spoke), len(heard))
    mix = np.zeros(n, dtype=np.int32)
    mix[: len(spoke)] += spoke
    mix[: len(heard)] += heard
    return np.clip(mix, -32768, 32767).astype(np.int16)


def _wav(samples: np.ndarray) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(samples.tobytes())
    return buf.getvalue()


VERSION = 2


def segments(turns: list[dict], seconds: float, findings: list[dict] = ()) -> list[dict]:
    """One clip per turn, a little before and after it, never longer than LONGEST. Plus one
    per finding, because some behaviour, like talking over someone, spans two turns."""
    out = []
    for f in findings:
        start = max(0.0, f["start"] - 1.0)
        end = min(seconds, f["end"] + 1.0, start + LONGEST)
        if end - start >= 0.8:
            out.append({"turn": f.get("turn"), "who": "both", "start": round(start, 2), "end": round(end, 2), "note": f["title"]})
    for t in turns:
        start = max(0.0, t["start"] - 0.5)
        end = min(seconds, t["end"] + 0.5, start + LONGEST)
        if end - start >= 0.8:
            out.append({"turn": t["n"], "who": t["who"], "start": round(start, 2), "end": round(end, 2)})
    return out


def _unit(v) -> list[float]:
    v = np.asarray(v, dtype=np.float32)
    return (v / (np.linalg.norm(v) or 1.0)).round(5).tolist()


def build_index(call_id: str, api_key: str) -> list[dict]:
    """Embed every turn of one call. Saved next to the recording, so it is done once."""
    saved = store.read_json(call_id, "index.json")
    if saved and saved.get("model") == EMBED_MODEL and saved.get("version") == VERSION:
        return saved["segments"]
    report = store.read_json(call_id, "report.json")
    if not report or not store.fetch(call_id):
        return []
    folder = store.ROOT / call_id
    mix = _mix(folder)
    segs = segments(report["turns"], len(mix) / RATE, report["findings"])
    client = genai.Client(api_key=api_key)
    for i in range(0, len(segs), 20):
        batch = segs[i : i + 20]
        res = client.models.embed_content(
            model=EMBED_MODEL,
            contents=[types.Content(parts=[types.Part.from_bytes(data=_wav(mix[int(s["start"] * RATE) : int(s["end"] * RATE)]), mime_type="audio/wav")]) for s in batch],
            config=types.EmbedContentConfig(output_dimensionality=DIMENSIONS),
        )
        for s, e in zip(batch, res.embeddings):
            s["v"] = _unit(e.values)
    (folder / "index.json").write_text(json.dumps({"model": EMBED_MODEL, "version": VERSION, "segments": segs}))
    store.put(call_id, "index.json")
    return segs


class Match(BaseModel):
    clip: int
    why: str


class Judged(BaseModel):
    answer: str
    matches: list[Match]


def ask(call_ids: list[str], labels: dict[str, dict], question: str, api_key: str) -> dict:
    """The moments across these calls that best show what the question asks about."""
    with ThreadPoolExecutor(8) as pool:
        indexes = dict(zip(call_ids, pool.map(lambda c: build_index(c, api_key), call_ids)))
    pool_ = [(cid, s) for cid, segs in indexes.items() for s in segs if "v" in s]
    if not pool_:
        return {"answer": "There are no finished calls with reports to search yet.", "moments": []}
    client = genai.Client(api_key=api_key)
    q = client.models.embed_content(model=EMBED_MODEL, contents=question, config=types.EmbedContentConfig(output_dimensionality=DIMENSIONS))
    qv = np.asarray(_unit(q.embeddings[0].values))
    scores = np.asarray([s["v"] for _, s in pool_]) @ qv
    best = [pool_[i] for i in np.argsort(-scores)[:SHORTLIST]]

    parts, mixes = [], {}
    for k, (cid, s) in enumerate(best, 1):
        if cid not in mixes:
            mixes[cid] = _mix(store.ROOT / cid)
        who = {"agent": "a turn by the agent", "caller": "a turn by the caller"}.get(s["who"], "a stretch where both may be talking")
        marked = f" The timing measured from the two separate tracks marked this moment: {s['note']}." if s.get("note") else ""
        parts += [f"Clip {k}: {who}, from a call with the caller '{labels[cid]['caller']}'.{marked}",
                  types.Part.from_bytes(data=_wav(mixes[cid][int(s["start"] * RATE) : int(s["end"] * RATE)]), mime_type="audio/wav")]
    parts.append(f"""These clips come from test calls to a voice agent. In each, a test caller (an AI playing a person) talks with the agent.

The tester asks: {question}

Listen to the clips. The clips mix both sides into one track, so overlap can be hard to hear; where a clip carries a timing note, trust it, because it was measured from each side's own track. Keep only clips that really show what the tester asks about, best first, and say in one short sentence what happens in each. If none do, return no matches. Then answer the tester in one or two plain sentences, based only on what you heard. In the answer and in each sentence, describe what happens; never mention clip numbers.""")
    res = client.models.generate_content(
        model=JUDGE_MODEL, contents=parts,
        config=types.GenerateContentConfig(response_mime_type="application/json", response_schema=Judged),
    )
    judged = Judged.model_validate(json.loads(res.text))
    moments = []
    for m in judged.matches:
        if 1 <= m.clip <= len(best) and not any(x["clip"] == m.clip for x in moments):
            cid, s = best[m.clip - 1]
            moments.append({"clip": m.clip, "call_id": cid, "start": s["start"], "end": s["end"], "who": s["who"], "why": m.why, **labels[cid]})
    return {"answer": judged.answer, "moments": moments, "searched": len(pool_), "calls": len(call_ids)}
