"""Run only the stand-in clinic agent in a room, and print a join token for a caller.

Lets you try the "call your agent" form without an agent of your own.
Usage: uv run python scripts/standin_agent.py [seconds]
"""

import asyncio
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
from app.caller import run_call  # noqa: E402
from app.selftest import AGENT, mint  # noqa: E402

if __name__ == "__main__":
    load_dotenv(ROOT / ".env")
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 120
    room = f"standin-{int(time.time())}"
    print("LiveKit URL:", os.environ["LIVEKIT_URL"])
    print("Join token: ", mint(room, "pasted-caller"), flush=True)
    asyncio.run(
        run_call(
            api_key=os.environ["GEMINI_API_KEY"], instructions=AGENT, out_dir=ROOT / "recordings" / room,
            url=os.environ["LIVEKIT_URL"], token=mint(room, "stand-in-agent"), max_seconds=seconds,
            label="agent", voice="Kore", hello_after=None,
        )
    )
