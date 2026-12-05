"""Print a join token for a room. Usage: uv run python scripts/mint_token.py ROOM IDENTITY"""

import os
import sys

from dotenv import load_dotenv
from livekit import api


def mint(room: str, identity: str) -> str:
    load_dotenv()
    return (
        api.AccessToken(os.environ["LIVEKIT_API_KEY"], os.environ["LIVEKIT_API_SECRET"])
        .with_identity(identity)
        .with_grants(api.VideoGrants(room_join=True, room=room))
        .to_jwt()
    )


if __name__ == "__main__":
    print(mint(sys.argv[1], sys.argv[2]))
