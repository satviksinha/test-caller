"""A Gemini live voice on a call.

It hears the other side through a transport, speaks back, and records both
sides on one clock so the scorer can measure gaps and overlap.
"""

import asyncio
import json
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from google import genai
from google.genai import types

from app import audio
from app.manners import MANNERS, Manner
from app.transport import HEAR_RATE, SPEAK_RATE, LiveKitTransport, Transport

LIVE_MODEL = "gemini-4-live"
DEAD_AIR = 10.0  # seconds of silence from both sides before the caller speaks up


@dataclass
class Track:
    """Mono 16-bit audio placed on the call's clock."""

    rate: int
    chunks: list[tuple[int, np.ndarray]] = field(default_factory=list)

    def put(self, start_sample: int, samples: np.ndarray) -> None:
        self.chunks.append((start_sample, samples))

    def cut_after(self, sample: int) -> None:
        """Drop audio scheduled after this point. Used when speech is cut off."""
        kept = []
        for start, data in self.chunks:
            if start >= sample:
                continue
            kept.append((start, data[: sample - start]))
        self.chunks = kept

    def window(self, start: float, end: float) -> np.ndarray:
        """The audio between two moments of the call, with silence where nothing was said."""
        a, b = int(start * self.rate), int(end * self.rate)
        out = np.zeros(max(b - a, 0), dtype=np.int16)
        for at, data in reversed(self.chunks):
            if at + len(data) < a - self.rate:  # chunks are in order, so everything earlier is older still
                break
            lo, hi = max(at, a), min(at + len(data), b)
            if lo < hi:
                out[lo - a : hi - a] = data[lo - at : hi - at]
        return out

    def render(self, total_seconds: float) -> np.ndarray:
        out = np.zeros(int(total_seconds * self.rate) + 1, dtype=np.int16)
        for start, data in self.chunks:
            end = min(start + len(data), len(out))
            if start < end:
                out[start:end] = data[: end - start]
        return out

    def save(self, path: Path, total_seconds: float) -> None:
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(self.rate)
            w.writeframes(self.render(total_seconds).tobytes())


@dataclass
class CallResult:
    seconds: float
    heard_path: Path
    spoke_path: Path
    transcript_path: Path
    transcript: list[dict]


async def run_call(
    *,
    api_key: str,
    instructions: str,
    out_dir: Path,
    transport: Transport | None = None,
    url: str | None = None,
    token: str | None = None,
    max_seconds: float = 60,
    opening_cue: str | None = None,
    voice: str | None = None,
    label: str = "caller",
    live_lines: list[dict] | None = None,
    hello_after: float | None = 6,
    manner: Manner | None = None,
    sees: bytes | None = None,
    on_audio=None,
) -> CallResult:
    """Talk until the time limit or until the other side leaves, and save both sides.

    Give a transport, or a LiveKit url and token. `opening_cue` makes this voice
    speak first; leave it out for a caller who waits for the agent's greeting.
    Pass a list as `live_lines` to watch the transcript fill in during the call.
    If the line is silent for `hello_after` seconds at the start, the caller says
    hello, as a person would. `manner` is a difficult way of speaking, done by
    changing what the model hears and how its voice goes out. `sees` is a JPEG of
    what the agent shows its users, handed to the caller so it can talk about it.
    `on_audio` is called with both sides mixed, 16 kHz mono, a little behind the call,
    so someone can listen while it runs.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    manner = manner or MANNERS["plain"]
    instructions = instructions + manner.brief
    if sees:
        instructions += " You have been given a picture. It is what the agent is showing you on your screen during this call. When you talk about it, describe only what is really in it."
    if transport is None:
        transport = LiveKitTransport(url, token, label)
    # The SDK default API version rejects live sessions with a 404; v1beta accepts them.
    client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
    config = types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        system_instruction=instructions,
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
    )
    if voice:
        config.speech_config = types.SpeechConfig(
            voice_config=types.VoiceConfig(prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice))
        )

    t0 = time.monotonic()
    await transport.connect()

    def now() -> float:
        return time.monotonic() - t0

    heard = Track(HEAR_RATE)
    spoke = Track(SPEAK_RATE)
    transcript: list[dict] = live_lines if live_lines is not None else []
    sound = {"heard": False, "spoke": False}
    # Shared between the two loops. `deaf_until`: feed Gemini silence until then, so it
    # neither waits for the agent to finish nor gets cut off by it. `playhead`: when the
    # caller's queued speech will finish playing.
    state = {"deaf_until": 0.0, "playhead": 0.0, "cut_in_pending": False, "last_heard": 0.0}
    silence = np.zeros(HEAR_RATE // 100, dtype=np.int16).tobytes()
    stats = {"resyncs": 0, "resync_ms": [], "frames": 0, "frame_ms": 0, "max_queue": 0}

    async with client.aio.live.connect(model=LIVE_MODEL, config=config) as session:

        async def listen() -> None:
            """Other side's audio -> Gemini, and onto the heard track."""
            pos = None
            talking_since = None  # when the agent's current stretch of speech began
            last_loud = -10.0
            cut_in_this_stretch = False
            async for arrived, pcm in transport.heard():
                wall = int((arrived - t0) * HEAR_RATE) - len(pcm)
                # Chunks follow one another. Follow the arrival clock only if we drift.
                if pos is None or abs(wall - pos) > HEAR_RATE // 5:
                    if pos is not None:
                        stats["resyncs"] += 1
                        stats["resync_ms"].append(round((wall - pos) * 1000 / HEAR_RATE))
                    pos = max(wall, 0)
                stats["frames"] += 1
                stats["frame_ms"] = round(len(pcm) * 1000 / HEAR_RATE, 1)
                stats["max_queue"] = max(stats["max_queue"], getattr(getattr(transport, "_queue", None), "qsize", lambda: 0)())
                heard.put(pos, pcm)
                if not sound["heard"] and np.abs(pcm).max() > 1500:
                    sound["heard"] = True
                pos += len(pcm)

                t = now()
                if np.abs(pcm).max() > 1500:
                    if talking_since is None:
                        talking_since = t
                    last_loud = state["last_heard"] = t
                elif talking_since is not None and t - last_loud > 0.5:
                    talking_since, cut_in_this_stretch = None, False
                if (
                    manner.interrupt_after
                    and talking_since is not None
                    and not cut_in_this_stretch
                    and t - talking_since >= manner.interrupt_after
                    and t >= state["playhead"]
                    and t >= state["deaf_until"]
                ):
                    # Stop listening. Gemini hears the agent trail off and starts its reply
                    # while the agent is in fact still mid-sentence.
                    cut_in_this_stretch = True
                    state["deaf_until"], state["cut_in_pending"] = t + 4.0, True
                    transcript.append({"t": round(t, 2), "who": label, "event": "stopped listening to cut in"})

                deaf = t < state["deaf_until"]
                await session.send_realtime_input(
                    audio=types.Blob(data=silence if deaf else pcm.tobytes(), mime_type=f"audio/pcm;rate={HEAR_RATE}")
                )

        async def speak() -> None:
            """Gemini audio -> other side, and onto the spoke track."""
            new_turn = True
            while True:
                async for msg in session.receive():
                    content = msg.server_content
                    if content is None:
                        continue
                    if content.interrupted:
                        transport.stop_speaking()
                        state["playhead"] = now()
                        spoke.cut_after(int(state["playhead"] * SPEAK_RATE))
                        transcript.append({"t": round(now(), 2), "who": label, "event": "cut off"})
                        new_turn = True
                    if content.turn_complete:
                        new_turn = True
                    if content.output_transcription and content.output_transcription.text:
                        transcript.append({"t": round(now(), 2), "who": label, "text": content.output_transcription.text})
                    if content.input_transcription and content.input_transcription.text:
                        transcript.append({"t": round(now(), 2), "who": "other", "text": content.input_transcription.text})
                    for part in (content.model_turn.parts if content.model_turn else None) or []:
                        blob = part.inline_data
                        if blob is None or not blob.data:
                            continue
                        pcm = manner.shape(np.frombuffer(blob.data, dtype=np.int16).copy())
                        start = max(now(), state["playhead"])
                        if new_turn:
                            new_turn = False
                            if manner.reply_pause:
                                # Sit in silence first. Real silence goes down the line so timing stays true.
                                transcript.append({"t": round(now(), 2), "who": label, "event": f"paused {manner.reply_pause:.0f} s before answering"})
                                await transport.speak(np.zeros(int(manner.reply_pause * SPEAK_RATE), dtype=np.int16))
                                start += manner.reply_pause
                        spoke.put(int(start * SPEAK_RATE), pcm)
                        state["playhead"] = start + len(pcm) / SPEAK_RATE
                        if manner.reply_pause or state["cut_in_pending"] or manner.interrupt_after and now() < state["deaf_until"]:
                            # Keep not listening until this speech has finished playing.
                            state["deaf_until"] = state["playhead"] + 0.2
                            state["cut_in_pending"] = False
                        sound["spoke"] = True
                        await transport.speak(pcm)

        if sees:
            # Context, not a turn: the caller can look at it but is not asked to speak yet.
            await session.send_client_content(
                turns=types.Content(role="user", parts=[
                    types.Part.from_bytes(data=sees, mime_type="image/jpeg"),
                    types.Part(text="(This picture is on your screen for the whole call. Do not speak yet.)"),
                ]),
                turn_complete=False,
            )
        async def relay() -> None:
            """Both sides, mixed as the call goes. It runs 0.4 s behind so speech queued ahead is in place."""
            sent = 0.0
            while True:
                await asyncio.sleep(0.1)
                upto = now() - 0.4
                if upto - sent < 0.1:
                    continue
                theirs = heard.window(sent, upto)
                ours = audio.resample(spoke.window(sent, upto), SPEAK_RATE, HEAR_RATE)
                n = min(len(theirs), len(ours))
                mix = np.clip(theirs[:n].astype(np.int32) + ours[:n], -32768, 32767).astype(np.int16)
                sent = upto
                on_audio(mix.tobytes())

        tasks = [asyncio.create_task(listen()), asyncio.create_task(speak())]
        if on_audio:
            tasks.append(asyncio.create_task(relay()))
        if opening_cue:
            await session.send_realtime_input(text=opening_cue)
        said_hello = False
        last_nudge = 0.0
        try:
            while now() < max_seconds and not transport.other_side_left():
                if hello_after and not said_hello and now() > hello_after and not (sound["heard"] or sound["spoke"]):
                    said_hello = True
                    transcript.append({"t": round(now(), 2), "who": label, "event": "line was silent, said hello"})
                    await session.send_realtime_input(text="(The line has been silent since you connected. Say hello and ask if anyone is there.)")
                quiet_since = max(state["last_heard"], state["playhead"], last_nudge)
                if sound["heard"] and now() - quiet_since > DEAD_AIR:
                    # Both sides are waiting for the other. A person would say something.
                    last_nudge = now()
                    transcript.append({"t": round(now(), 2), "who": label, "event": f"nobody spoke for {DEAD_AIR:.0f} s, so the caller spoke up"})
                    await session.send_realtime_input(text="(Nobody has spoken for a while. Say something to move the conversation on, in character.)")
                for task in tasks:
                    if task.done() and task.exception():
                        raise task.exception()
                await asyncio.sleep(0.25)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    total = now()
    await transport.close()

    heard_path = out_dir / f"{label}-heard.wav"
    spoke_path = out_dir / f"{label}-spoke.wav"
    transcript_path = out_dir / f"{label}-transcript.json"
    heard.save(heard_path, total)
    spoke.save(spoke_path, total)
    transcript_path.write_text(json.dumps(transcript, ensure_ascii=False, indent=1))
    (out_dir / f"{label}-stats.json").write_text(json.dumps({**stats, "resync_ms": stats["resync_ms"][:40], "seconds": round(total, 1)}))
    return CallResult(total, heard_path, spoke_path, transcript_path, transcript)
