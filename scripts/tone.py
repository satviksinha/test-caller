"""Join a LiveKit room and play a three-second tone.

Usage: LIVEKIT_TOKEN=$(uv run python scripts/mint_token.py ROOM caller) uv run python scripts/tone.py
"""

import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent.parent))
from app.tone import play_tone  # noqa: E402

if __name__ == "__main__":
    load_dotenv()
    print(asyncio.run(play_tone(os.environ["LIVEKIT_URL"], os.environ["LIVEKIT_TOKEN"])))
