# Test Caller

Difficult callers for your voice agent.

Testing a voice agent usually means talking to it yourself, so you only ever test it with your own voice and your own patience. Test Caller does the talking for you. A Gemini voice joins a call with your agent as a person we describe, both sides are recorded on one clock, and you see who spoke when and how long the agent took to reply.

Built in a day at JustBuildLah with Gemini 4, 5 December 2026.

## How it works

1. The caller is a `gemini-4-live` voice session with a brief: who it is and what it wants.
2. It joins a LiveKit room as an ordinary participant. The agent under test is in the same room.
3. The agent's audio is streamed to Gemini. Gemini's audio is played into the room.
4. Each side is saved as its own track. Speech and silence are found from the audio, not from transcripts, because transcript timing lags the speech by seconds.
5. A scorer measures reply delay and talk-over from the two tracks. Then `gemini-4-hydrogen` listens to the recording and marks faults the numbers cannot show, such as asking again for a name it was already given. Gemini says which turn a fault is in, and the turn's measured time is used, so the model never decides where a finding sits.

It tests an agent from the outside, so it works whatever the agent is built with.

## Difficult callers

A live voice model is polite: told to interrupt, it still waits its turn. So the difficult habits are done in code around the model.

- **Interrupts.** A couple of seconds into the agent's reply, the caller stops being fed the agent's audio. Gemini hears the agent trail off and starts talking while the agent is still mid-sentence.
- **Mumbles.** The caller's voice goes out at a fifth of the volume with blurred consonants.
- **Pauses before answering.** Five seconds of real silence go down the line before each reply.

## Run it

You need Python 3.12, [uv](https://docs.astral.sh/uv/), a Gemini API key and a LiveKit project.

```bash
cp .env.example .env   # then fill it in
uv sync
uv run uvicorn app.main:app --port 8765
```

Open http://localhost:8765 and press "Run a 40-second test call". With no agent of your own, the caller talks to a stand-in: a second Gemini voice playing a clinic booking assistant.

## Layout

| Path | What it does |
|---|---|
| `app/caller.py` | The Gemini voice in the room, and the recording |
| `app/manners.py` | Difficult ways of speaking: interrupts, mumbles, pauses |
| `app/transport.py` | How audio reaches the agent. LiveKit today; one small interface |
| `app/audio.py` | Finds speech in a track, mixes two tracks |
| `app/scorer.py` | Reply delay and talk-over, measured from the two tracks |
| `app/listener.py` | Gemini listens to the recording and marks the agent's faults |
| `tests/test_scorer.py` | The scorer checked on tracks where the answer is known |
| `app/selftest.py` | The stand-in agent and a caller to test it with |
| `app/calls.py` | Lists calls, describes one for the page, starts a call |
| `app/store.py` | Recordings on disk and in Cloud Storage |
| `app/static/index.html` | The page |
| `docs/design.md` | What we set out to build and why |

## Licence

MIT
