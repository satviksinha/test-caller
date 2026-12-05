import asyncio
import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

load_dotenv(Path(__file__).parent.parent / ".env")

from app import calls, planner, store  # noqa: E402
from app.selftest import AGENT  # noqa: E402
from app.tone import play_tone  # noqa: E402

STATIC = Path(__file__).parent / "static"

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
    url: str
    token: str
    brief: str
    seconds: float = 60
    name: str = ""
    caller: str = ""
    manner: str = "plain"


@app.post("/api/calls")
async def start_call(req: CallRequest) -> dict:
    """Call the agent in the room this token opens."""
    if not req.url.startswith(("wss://", "ws://")):
        raise HTTPException(400, "The LiveKit URL should start with wss://")
    if not req.token.strip() or not req.brief.strip():
        raise HTTPException(400, "A join token and a caller brief are both needed.")
    if calls.busy():
        raise HTTPException(409, "A call is already running. Wait for it to finish.")
    seconds = max(10, min(req.seconds, 180))
    return {"id": calls.start_call(req.url.strip(), req.token.strip(), req.brief.strip(), seconds, os.environ["GEMINI_API_KEY"], req.name.strip()[:60], req.caller.strip()[:60], req.manner)}


class PlanRequest(BaseModel):
    demo: bool = False
    about: str = ""
    instructions: str = ""
    count: int = 3


@app.post("/api/plan")
async def make_plan(req: PlanRequest) -> dict:
    """Gemini reads what the agent is for and proposes callers. Nothing is called yet."""
    about, instructions = req.about.strip()[:500], req.instructions.strip()[:20000]
    if req.demo:
        about, instructions = "A phone booking assistant for a family clinic.", AGENT
    if not about and not instructions:
        raise HTTPException(400, "Say what the agent is for, or paste its instructions.")
    try:
        callers = await asyncio.to_thread(planner.plan, about, instructions, req.count, os.environ["GEMINI_API_KEY"])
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
    else:
        if not req.url.startswith(("wss://", "ws://")):
            raise HTTPException(400, "The LiveKit URL should start with wss://")
        if len(tokens) < len(callers):
            raise HTTPException(400, f"Each call needs its own join token: {len(callers)} needed, {len(tokens)} given.")
    if calls.busy():
        raise HTTPException(409, "A call is already running. Wait for it to finish.")
    first = calls.start_batch(
        callers, max(20, min(req.seconds, 180)), os.environ["GEMINI_API_KEY"], demo=req.demo,
        name=req.name.strip()[:60], url=req.url.strip(), tokens=tokens, agent_brief=req.agent_brief.strip()[:20000],
    )
    return {"id": first, "queued": len(callers) - 1}


@app.get("/api/defaults")
def defaults() -> dict:
    return {"brief": calls.DEFAULT_BRIEF, "manners": calls.describe_all()}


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
