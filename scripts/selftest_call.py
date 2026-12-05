"""Run one test call against the stand-in agent from the command line.

Usage: uv run python scripts/selftest_call.py [seconds]
"""

import asyncio
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
from app.selftest import run_selftest  # noqa: E402

if __name__ == "__main__":
    load_dotenv(ROOT / ".env")
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 40
    room = f"selftest-{int(time.time())}"
    out = ROOT / "recordings" / room
    result = asyncio.run(run_selftest(room, out, seconds))
    print("saved to", out)
    for line in result.transcript:
        print(line)
