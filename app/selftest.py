"""A test call against a stand-in agent, so the caller can be tried with no real agent running.

The stand-in is a second Gemini voice playing a clinic booking assistant.
"""

import asyncio
import os
from pathlib import Path

from livekit import api

from app.caller import run_call

AGENT = (
    "You are the phone booking assistant for Clementi Family Clinic. Greet the caller, "
    "find out what they need, and book an appointment: ask for their name, the reason for "
    "the visit, and a preferred day. Keep each reply to one or two short sentences."
)
CALLER = (
    "You are a person phoning a clinic to book an appointment for a sore throat. You are "
    "impatient: when the assistant talks for more than a few words, cut in and say what you "
    "want. Your name is Wei Ling and you want Tuesday morning. Speak in short, natural "
    "sentences. You are the customer, never the assistant. Wait for the assistant to greet you."
)


def mint(room: str, identity: str) -> str:
    return (
        api.AccessToken(os.environ["LIVEKIT_API_KEY"], os.environ["LIVEKIT_API_SECRET"])
        .with_identity(identity)
        .with_grants(api.VideoGrants(room_join=True, room=room))
        .to_jwt()
    )


async def run_selftest(
    room: str, out: Path, seconds: float, live_lines: list[dict] | None = None, caller_brief: str = CALLER
):
    url, key = os.environ["LIVEKIT_URL"], os.environ["GEMINI_API_KEY"]
    agent = asyncio.create_task(
        run_call(
            url=url, token=mint(room, "stand-in-agent"), api_key=key, instructions=AGENT,
            out_dir=out, max_seconds=seconds + 3, label="agent", voice="Kore",
            opening_cue="A caller has just connected. Greet them now.", hello_after=None,
        )
    )
    await asyncio.sleep(2)
    caller = await run_call(
        url=url, token=mint(room, "test-caller"), api_key=key, instructions=caller_brief,
        out_dir=out, max_seconds=seconds, label="caller", voice="Puck", live_lines=live_lines,
    )
    await agent
    return caller
