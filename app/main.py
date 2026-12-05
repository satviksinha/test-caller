import asyncio
import base64
import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

load_dotenv(Path(__file__).parent.parent / ".env")

from app import calls, join, planner, store  # noqa: E402
from app.selftest import AGENT  # noqa: E402
from app.tone import play_tone  # noqa: E402

STATIC = Path(__file__).parent / "static"


def picture(data: str) -> bytes | None:
    """The JPEG the page sent as what the agent's users see, or nothing."""
    if not data:
        return None
    try:
        raw = base64.b64decode(data.split(",", 1)[-1], validate=True)
    except ValueError:
        raise HTTPException(400, "The picture could not be read.") from None
    if not raw.startswith(b"\xff\xd8") or len(raw) > 3_000_000:
        raise HTTPException(400, "The picture should be a JPEG under 3 MB.")
    return raw

app = FastAPI(title="Test Caller")


class RoomTarget(BaseModel):
    url: str
    token: str


@app.get("/health")  # Cloud Run reserves /healthz and answers it with its own 404
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/tone")
async def tone(target: RoomTarget) -> dict:
    """Join the room the caller was given and play a tone. Proves the connection works."""
    return await play_tone(target.url, target.token)


@app.get("/api/calls")
def list_calls() -> list[dict]:
    return calls.list_calls()


class DemoRequest(BaseModel):
    brief: str = ""
    caller: str = ""
    seconds: float = 40
    manner: str = "plain"


@app.post("/api/calls/selftest")
async def start_selftest(req: DemoRequest | None = None) -> dict:
    """Start a 40-second call between the caller and the stand-in clinic agent."""
    missing = [k for k in ("GEMINI_API_KEY", "LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET") if not os.environ.get(k)]
    if missing:
        raise HTTPException(503, "This server is missing settings for the stand-in call: " + ", ".join(missing))
    if calls.busy():
        raise HTTPException(409, "A call is already running. Wait for it to finish.")
    req = req or DemoRequest()
    seconds = max(20, min(req.seconds, 120))
    return {"id": calls.start_selftest(seconds, req.brief.strip(), req.caller.strip()[:60], req.manner)}


class CallRequest(BaseModel):
    url: str = ""
    token: str = ""
    endpoint: str = ""
    auth: str = ""
    image: str = ""
    brief: str
    seconds: float = 60
    name: str = ""
    caller: str = ""
    manner: str = "plain"


@app.post("/api/calls")
async def start_call(req: CallRequest) -> dict:
    """Call the agent in the room this token opens."""
    url, token, sees = req.url.strip(), req.token.strip(), picture(req.image)
    if not req.brief.strip():
        raise HTTPException(400, "A caller brief is needed.")
    if calls.busy():
        raise HTTPException(409, "A call is already running. Wait for it to finish.")
    if req.endpoint.strip():
        url, token = await seat(req.endpoint.strip(), req.auth.strip(), url)
    if not url.startswith(("wss://", "ws://")):
        raise HTTPException(400, "The LiveKit URL should start with wss://")
    if not token:
        raise HTTPException(400, "A join token or a session endpoint is needed.")
    seconds = max(10, min(req.seconds, 180))
    return {"id": calls.start_call(url, token, req.brief.strip(), seconds, os.environ["GEMINI_API_KEY"], req.name.strip()[:60], req.caller.strip()[:60], req.manner, sees=sees)}


async def seat(endpoint: str, auth: str, url: str) -> tuple[str, str]:
    try:
        return await asyncio.to_thread(join.fetch_seat, endpoint, auth, url)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None
    except Exception as exc:
        raise HTTPException(502, f"The session endpoint did not answer: {type(exc).__name__}: {exc}"[:200]) from None


class PlanRequest(BaseModel):
    demo: bool = False
    about: str = ""
    instructions: str = ""
    count: int = 3
    image: str = ""


@app.post("/api/plan")
async def make_plan(req: PlanRequest) -> dict:
    """Gemini reads what the agent is for and proposes callers. Nothing is called yet."""
    about, instructions = req.about.strip()[:1000], req.instructions.strip()[:20000]
    sees = None if req.demo else picture(req.image)
    if req.demo:
        about, instructions = "A phone booking assistant for a family clinic.", AGENT
    if not about and not instructions:
        raise HTTPException(400, "Say what the agent is for, or paste its instructions.")
    try:
        callers = await asyncio.to_thread(planner.plan, about, instructions, req.count, os.environ["GEMINI_API_KEY"], sees)
    except Exception as exc:
        raise HTTPException(502, f"Gemini could not plan the callers: {type(exc).__name__}") from exc
    if not callers:
        raise HTTPException(502, "Gemini returned no callers. Try again.")
    return {"callers": callers, "model": planner.PLAN_MODEL}


class BatchCaller(BaseModel):
    name: str
    brief: str
    manner: str = "plain"


class BatchRequest(BaseModel):
    demo: bool = True
    callers: list[BatchCaller]
    seconds: float = 60
    name: str = ""
    url: str = ""
    tokens: list[str] = []
    endpoint: str = ""
    auth: str = ""
    image: str = ""
    agent_brief: str = ""


@app.post("/api/batches")
async def start_batch(req: BatchRequest) -> dict:
    """Run several callers against one agent, one after another."""
    callers = [{"name": c.name.strip()[:60] or f"Caller {i + 1}", "brief": c.brief.strip(), "manner": c.manner} for i, c in enumerate(req.callers)]
    if not 1 <= len(callers) <= planner.MAX_CALLERS or not all(c["brief"] for c in callers):
        raise HTTPException(400, f"Give one to {planner.MAX_CALLERS} callers, each with a brief.")
    tokens = [t.strip() for t in req.tokens if t.strip()]
    if req.demo:
        missing = [k for k in ("GEMINI_API_KEY", "LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET") if not os.environ.get(k)]
        if missing:
            raise HTTPException(503, "This server is missing settings for the demo agent: " + ", ".join(missing))
    elif req.endpoint.strip():
        try:
            join.check(req.endpoint.strip())
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
    else:
        if not req.url.startswith(("wss://", "ws://")):
            raise HTTPException(400, "The LiveKit URL should start with wss://")
        if len(tokens) < len(callers):
            raise HTTPException(400, f"Each call needs its own join token: {len(callers)} needed, {len(tokens)} given. A session endpoint avoids this.")
    if calls.busy():
        raise HTTPException(409, "A call is already running. Wait for it to finish.")
    sees = None if req.demo else picture(req.image)
    try:
        first = await calls.start_batch(
            callers, max(20, min(req.seconds, 180)), os.environ["GEMINI_API_KEY"], demo=req.demo,
            name=req.name.strip()[:60], url=req.url.strip(), tokens=tokens, endpoint=req.endpoint.strip(), auth=req.auth.strip(),
            agent_brief=req.agent_brief.strip()[:20000], sees=sees,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None
    except Exception as exc:  # the session endpoint could not be reached, or answered badly
        raise HTTPException(502, f"The session endpoint did not answer properly: {type(exc).__name__}: {exc}"[:200]) from None
    return {"id": first, "queued": len(callers) - 1}


@app.get("/api/defaults")
def defaults() -> dict:
    return {"brief": calls.DEFAULT_BRIEF, "manners": calls.describe_all()}


@app.get("/api/agents/summary")
async def agent_summary(name: str) -> dict:
    """All calls to one agent, with their findings pooled and grouped."""
    summary = await asyncio.to_thread(calls.agent_summary, name)
    if not summary["runs"]:
        raise HTTPException(404, "No calls to that agent yet.")
    return summary


class AskRequest(BaseModel):
    name: str
    question: str


@app.post("/api/agents/ask")
async def ask_agent(req: AskRequest) -> dict:
    """Find the moments across one agent's calls that show what the tester asks about."""
    question = req.question.strip()[:300]
    if not question:
        raise HTTPException(400, "Ask a question first.")
    try:
        return await asyncio.to_thread(calls.ask_agent, req.name, question, os.environ["GEMINI_API_KEY"])
    except Exception as exc:
        raise HTTPException(502, f"Gemini could not search the calls: {type(exc).__name__}"[:200]) from exc


@app.get("/api/calls/{call_id}")
def get_call(call_id: str) -> dict:
    if "/" in call_id or ".." in call_id:
        raise HTTPException(400, "bad call id")
    try:
        return calls.describe(call_id)
    except FileNotFoundError:
        raise HTTPException(404, "no such call") from None


@app.post("/api/calls/{call_id}/report")
async def make_report(call_id: str) -> dict:
    """Build, or rebuild, the report for a finished call."""
    if "/" in call_id or ".." in call_id:
        raise HTTPException(400, "bad call id")
    try:
        return await asyncio.to_thread(calls.build_report, call_id)
    except FileNotFoundError:
        raise HTTPException(404, "no such call") from None


@app.get("/api/calls/{call_id}/live")
async def live_audio(call_id: str) -> StreamingResponse:
    """The call's sound while it runs: both sides mixed, raw 16 kHz mono 16-bit, about half a second behind."""
    state = calls.running.get(call_id)
    if not state or state["status"] != "running" or "listeners" not in state:
        raise HTTPException(404, "That call is not running.")
    if len(state["listeners"]) >= 8:
        raise HTTPException(429, "Too many people are listening to this call.")
    q: asyncio.Queue = asyncio.Queue(maxsize=100)
    state["listeners"].add(q)

    async def stream():
        try:
            while (chunk := await q.get()) is not None:
                yield chunk
        finally:
            state["listeners"].discard(q)

    return StreamingResponse(stream(), media_type="application/octet-stream", headers={"cache-control": "no-store", "x-accel-buffering": "no"})


@app.get("/api/calls/{call_id}/audio")
def get_audio(call_id: str) -> FileResponse:
    if "/" in call_id or ".." in call_id:
        raise HTTPException(400, "bad call id")
    path = calls.ROOT / call_id / "both.wav"
    if not store.fetch(call_id) or not path.exists():
        raise HTTPException(404, "no audio yet")
    return FileResponse(path, media_type="audio/wav")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
