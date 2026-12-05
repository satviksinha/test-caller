"""Checks for the step that makes Gemini's proposed callers safe to run. No model is called."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.planner import MAX_CALLERS, TAIL, clean  # noqa: E402


def caller(**over) -> dict:
    return {"name": "Rushed parent", "about": "In a hurry.", "looking_for": "Dropped details.", "brief": "You are a parent in a hurry.", "manner": "interrupts", **over}


def test_unknown_way_of_speaking_becomes_plain():
    assert clean([caller(manner="shouts")])[0]["manner"] == "plain"
    assert clean([caller(manner="mumbles")])[0]["manner"] == "mumbles"


def test_brief_always_says_who_the_caller_is():
    brief = clean([caller()])[0]["brief"]
    assert brief.endswith(TAIL)
    already = clean([caller(brief="You are a patient. You are the user, never the agent.")])[0]["brief"]
    assert already.count("never the agent") == 1


def test_caller_with_no_brief_is_dropped():
    assert clean([caller(brief="  "), caller(name="Kept")])[0]["name"] == "Kept"
    assert len(clean([caller(brief=None)])) == 0


def test_missing_name_gets_a_label():
    assert clean([caller(name="")])[0]["name"] == "Caller 1"


def test_list_is_capped():
    assert len(clean([caller() for _ in range(12)], count=3)) == 3
    assert len(clean([caller() for _ in range(12)], count=99)) == MAX_CALLERS


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok  ", t.__name__)
    print(f"{len(tests)} passed")
