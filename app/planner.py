"""Before any call, Gemini reads what the agent is for and proposes who should phone it.

Each proposed caller pairs a person (the brief the caller voice is given) with a
way of speaking from `app.manners`. The list is a suggestion: the page lets the
user edit it before any call starts.
"""

import json

from google import genai
from google.genai import types
from pydantic import BaseModel

from app.manners import MANNERS

PLAN_MODEL = "gemini-4-hydrogen"
MAX_CALLERS = 5
TAIL = " You are the user, never the agent. Speak in short, natural sentences. Wait for the agent to speak first."


class Proposed(BaseModel):
    name: str
    about: str
    looking_for: str
    brief: str
    manner: str


class Plan(BaseModel):
    callers: list[Proposed]


def _prompt(about: str, instructions: str, count: int, has_picture: bool = False) -> str:
    ways = "\n".join(f"- {m.key}: {m.label}. {m.what}" for m in MANNERS.values())
    told = f"\nThe agent's own instructions:\n{instructions}\n" if instructions else ""
    if has_picture:
        unseen = "The attached picture is what the agent shows its users on screen. The caller will be shown it too, so a caller may talk about what is really in it. Do not invent anything else the caller would have to see."
    else:
        unseen = "The caller is a voice on the line and nothing more. It cannot see a screen, a picture or a document the agent shows its users. Never invent what such a thing contains: use only details given above, and where none are given, have the caller speak about it in general terms."
    return f"""You plan test calls for a voice agent. A test caller is an AI voice that phones the agent and plays a person, so the team can hear how the agent copes before real users do.

What the agent is for:
{about or "(not given, work it out from the instructions)"}
{told}
Propose {count} test callers. Each one is a person who would really use this agent, behaving in a way that could expose a different weakness. Aim them at this agent in particular: at the rules in its instructions, the details it has to collect, the things it must refuse, and the kinds of people it serves. Do not propose abusive callers or anything a real user would not do.

{unseen}

Each caller also has a way of speaking, done by the test rig and not by the caller's script. The ways are:
{ways}
Use at least two different ways across the callers, and do not use the same difficult way twice.

For each caller give:
- name: two to four words, like a label on a list
- about: one sentence on who they are and how they behave
- looking_for: one sentence on the weakness this caller could expose in the agent
- brief: the instructions for the caller voice, written to it as "You are ...". Three to five sentences. Give concrete facts (a name, what they want, the details they will be asked for) so the call can be checked afterwards, and say exactly how they behave.
- manner: one of {", ".join(MANNERS)}"""


def clean(proposed: list[dict], count: int = MAX_CALLERS) -> list[dict]:
    """Make a model's proposals safe to run: known ways of speaking, a usable brief, a sane length."""
    callers = []
    for p in proposed:
        brief = " ".join(str(p.get("brief") or "").split())
        if not brief:
            continue
        if "never the agent" not in brief.lower():
            brief += TAIL
        manner = p.get("manner") if p.get("manner") in MANNERS else "plain"
        callers.append({
            "name": (str(p.get("name") or "").strip() or f"Caller {len(callers) + 1}")[:60],
            "about": str(p.get("about") or "").strip(),
            "looking_for": str(p.get("looking_for") or "").strip(),
            "brief": brief,
            "manner": manner,
        })
    return callers[: max(1, min(count, MAX_CALLERS))]


def plan(about: str, instructions: str, count: int, api_key: str, picture: bytes | None = None) -> list[dict]:
    count = max(1, min(count, MAX_CALLERS))
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=PLAN_MODEL,
        contents=([types.Part.from_bytes(data=picture, mime_type="image/jpeg")] if picture else []) + [_prompt(about.strip(), instructions.strip(), count, bool(picture))],
        config=types.GenerateContentConfig(response_mime_type="application/json", response_schema=Plan),
    )
    return clean(json.loads(response.text)["callers"], count)
