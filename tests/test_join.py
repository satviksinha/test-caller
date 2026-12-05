"""Checks for how the caller reads a session endpoint's reply, and which addresses it refuses."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.join import TOKEN_KEYS, URL_KEYS, check, find  # noqa: E402


def refused(endpoint: str, hosted: bool) -> bool:
    try:
        check(endpoint, hosted)
    except ValueError:
        return True
    return False


def test_token_found_at_the_top():
    assert find({"token": "abc", "url": "wss://x"}, TOKEN_KEYS) == "abc"
    assert find({"serverUrl": "wss://x", "participantToken": "abc"}, URL_KEYS) == "wss://x"


def test_token_found_when_nested():
    reply = {"content": {"room": "r1", "rtc": {"token": "abc", "url": "wss://x"}}}
    assert find(reply, TOKEN_KEYS) == "abc" and find(reply, URL_KEYS) == "wss://x"


def test_reply_without_a_token_gives_nothing():
    assert find({"ok": True, "items": [1, {"name": "x"}]}, TOKEN_KEYS) == ""


def test_local_use_may_call_localhost():
    assert not refused("http://127.0.0.1:8799/seat", hosted=False)


def test_hosted_site_refuses_private_addresses():
    assert refused("http://example.com/seat", hosted=True)          # not https
    assert refused("https://127.0.0.1/seat", hosted=True)           # this machine
    assert refused("https://169.254.169.254/token", hosted=True)    # cloud metadata server
    assert refused("https://10.0.0.5/seat", hosted=True)            # private network
    assert refused("ftp://example.com/seat", hosted=False)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok  ", t.__name__)
    print(f"{len(tests)} passed")
