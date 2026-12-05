"""Run one test call against the stand-in agent from the command line.

Usage: uv run python scripts/selftest_call.py [seconds] [plain|interrupts|mumbles|pauses]
"""

import asyncio
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
from app.manners import MANNERS  # noqa: E402
from app.selftest import run_selftest  # noqa: E402

if __name__ == "__main__":
    load_dotenv(ROOT / ".env")
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 40
    room = f"selftest-{int(time.time())}"
    out = ROOT / "recordings" / room
    manner = MANNERS[sys.argv[2]] if len(sys.argv) > 2 else None
    result = asyncio.run(run_selftest(room, out, seconds, manner=manner))
    print("saved to", out)
    for line in result.transcript:
        print(line)
