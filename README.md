# Test Caller

Difficult callers for your voice agent.

Testing a voice agent usually means talking to it yourself, so you only ever test it with your own voice and your own patience. Test Caller does the talking for you. A Gemini voice joins a call with your agent as a person you choose, both sides are recorded on one clock, and you get a report: how slow the agent was, when it talked over the caller, and what it got wrong, each with the moment to listen to.

Try it: https://test-caller-225360625770.asia-southeast1.run.app (the demo clinic agent needs no setup).

Built in a day at JustBuildLah with Gemini 4, 5 December 2026.

## How it works

1. The caller is a `gemini-4-live` voice session with a brief: who it is and what it wants.
2. It joins a LiveKit room as an ordinary participant. The agent under test is in the same room.
3. The agent's audio is streamed to Gemini. Gemini's audio is played into the room.
4. Each side is saved as its own track. Speech and silence are found from the audio, not from transcripts, because transcript timing lags the speech by seconds.
5. A scorer measures reply delay and talk-over from the two tracks. Then `gemini-4-hydrogen` listens to the recording and marks faults the numbers cannot show, such as asking again for a name it was already given. Gemini says which turn a fault is in, and the turn's measured time is used, so the model never decides where a finding sits.

It tests an agent from the outside, so it works whatever the agent is built with.

The call list is grouped by agent. Each agent has a page that pools every call to it: the typical reply delay across calls, and what keeps going wrong, grouped by kind and ranked by how many calls it showed up in. Each finding plays its moment in the recording.

You can also ask about an agent's calls in your own words, such as "where does the caller ask for the answer?". Every turn of every call, and every finding, is cut into a short clip of both sides and embedded as audio with `gemini-embedding-2`, so the question is matched against how the call sounded. The closest eight clips go to `gemini-4-hydrogen`, which listens and keeps only the ones that really show it. Each moment plays from the right spot.

While a call runs you hear both sides live, about half a second behind. Sound starts when you start the calls and follows the queue from one call to the next; a Mute button turns it off. The caller mixes the two tracks as it goes and the page plays them as they arrive.

## Who should call?

Gemini plans the callers. `gemini-4-hydrogen` reads what the agent is for and, if you paste them, the agent's own instructions. It proposes three callers, each a person who would really use the agent and each aimed at a different weak spot: a rule the agent must keep, a detail it has to collect, a kind of person it serves. Every proposal says what it is looking for. You can change any of them, leave one out, or add a caller of your own. Then one click runs them one after another and each call gets its own report.

Pasted instructions also go to the listening pass, so the report can say when the agent broke one of its own rules.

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

Open http://localhost:8765 and start a call. With no agent of your own, the caller talks to the demo agent: a second Gemini voice playing a clinic booking assistant.

## Test your own agent

Choose "My own agent". The caller needs a seat in a room with your agent, and there are two ways to give it one.

- **Paste a join token.** Your app already makes one each time a user starts a session. The caller takes that user's seat in that one room. One token opens one session, so this suits a single call.
- **Give a session endpoint.** This is the address your own app calls to start a session. Before every call the caller sends it a POST and reads a join token from the JSON that comes back (`token` or `participantToken`, with `url` or `serverUrl` for the LiveKit address). Each caller then starts its own fresh session, which is what running several in a row needs. If the endpoint needs signing in, give it an Authorization header.

If your agent shows its users something, such as a photograph to talk about, upload it as "What your users see". The caller is shown the picture and can talk about what is really in it. The planner and the listening pass see it too, so the report judges the agent against what was on screen.

The hosted site only calls public https endpoints. To reach an agent on your own machine, run Test Caller locally.

```bash
uv run python tests/test_scorer.py
uv run python tests/test_planner.py
uv run python tests/test_join.py
```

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
| `app/planner.py` | Gemini proposes callers from what the agent is for |
| `tests/test_planner.py` | The step that makes proposed callers safe to run |
| `app/search.py` | Indexes call moments as audio with Gemini embeddings and answers questions about them |
| `app/join.py` | Asks your app's session endpoint for a fresh seat before each call |
| `tests/test_join.py` | Reading an endpoint's reply, and which addresses are refused |
| `app/selftest.py` | The demo agent and a caller to test it with |
| `app/calls.py` | Lists calls, describes one for the page, starts a call or a queue of them |
| `app/store.py` | Recordings on disk and in Cloud Storage |
| `app/static/index.html` | The page |
| `docs/design.md` | What we set out to build and why |

## Licence

MIT
