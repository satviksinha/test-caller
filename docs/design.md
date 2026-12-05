# Test Caller: design

Built at JustBuildLah with Gemini 4, 5 December 2026.

## What it is

A tool for people who build voice agents. Gemini joins a call with your agent as a difficult person, records both sides, and reports the moments the agent got it wrong, each one playable.

## Why

Testing a voice agent today means talking to it yourself. You only ever test with your own voice and your own patience.

## Goals for today

- One connector: a LiveKit URL and a join token. The caller takes the user's seat.
- Gemini reads a one-line description and the agent's instructions, then proposes callers. The list can be edited before running.
- Each call pairs a person (written by Gemini for this agent) with a way of speaking (fixed list: interrupts, mumbles, switches language, long pauses, noisy background).
- Report per call: reply delay and talk-over time measured from the two audio tracks, plus moments Gemini marks after listening to the recording.
- Runs on Cloud Run.

## Not today

- Phone numbers or other connectors.
- Unattended batches. Each call is started by hand with its own token.
- Reading the agent's codebase. Stretch goal after 2:45 pm.

## Stretch, in this order

1. Search across test calls. Recordings and the listening notes are already stored, so index the notes with `gemini-embedding-2` and search them: "where did the agent talk over someone?"
2. A background agent that reads the agent's repo and writes the test plan.

## Models

- Caller voice: `gemini-4-live`.
- Listening pass and planner: `gemini-4-hydrogen`, the cheapest Gemini 4 model.

## Would make it a failure

- A report that is only Gemini's opinion. The delay and talk-over numbers must come from the audio.
- Any audio or secrets in the public repo.

## Approaches considered

1. **Join the call from outside (chosen).** Works with any agent whatever it is built with. Only needs a way to reach it.
2. Clone the agent's repo and run it inside our environment. Too slow to build, tied to one stack, and needs access to private code.
3. Feed the agent text and skip audio. Misses delay, interruptions and mishearing, which are the point.

## Parts

- `caller`: joins the room, pipes the agent's voice to Gemini's live audio model and Gemini's voice back. Stops at a time limit or when its goal is met.
- `recorder`: saves each side as its own track.
- `scorer`: delay and talk-over from the tracks, then a Gemini listening pass.
- `planner`: description and instructions in, list of callers out.
- Web page: connect, describe, pick callers, watch, read the report.

## My calls, open to change

- Python, FastAPI, one container.
- Recordings in a Cloud Storage bucket.
- One caller that tries to break the agent's rules is included by default.
- MIT licence.

## Order of work

1. Join a LiveKit room and play a tone (`scripts/tone.py`), locally and then from Cloud Run.
2. Gemini's voice in the room, hearing the agent back.
3. One full call, both tracks saved.
4. Numbers from the tracks.
5. Listening pass and report page.
6. More callers, then the planner.
