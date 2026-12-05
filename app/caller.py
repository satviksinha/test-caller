"""A Gemini live voice that sits in a LiveKit room as one participant.

It hears everyone else in the room, speaks back, and records both sides on one
clock so the scorer can measure gaps and overlap.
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
from livekit import rtc

LIVE_MODEL = "gemini-4-live"
HEAR_RATE = 16000  # what Gemini's live API takes in
SPEAK_RATE = 24000  # what it sends back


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
    url: str,
    token: str,
    api_key: str,
    instructions: str,
    out_dir: Path,
    max_seconds: float = 60,
    opening_cue: str | None = None,
    voice: str | None = None,
    label: str = "caller",
    live_lines: list[dict] | None = None,
) -> CallResult:
    """Join the room, talk until the time limit, and save both sides.

    `opening_cue` makes this voice speak first. Leave it out for a caller who
    waits for the agent's greeting. Pass a list as `live_lines` to watch the
    transcript fill in while the call runs.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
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

    room = rtc.Room()
    await room.connect(url, token)
    t0 = time.monotonic()

    def now() -> float:
        return time.monotonic() - t0

    source = rtc.AudioSource(SPEAK_RATE, 1, queue_size_ms=60_000)
    track = rtc.LocalAudioTrack.create_audio_track(label, source)
    await room.local_participant.publish_track(
        track, rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE)
    )

    heard = Track(HEAR_RATE)
    spoke = Track(SPEAK_RATE)
    transcript: list[dict] = live_lines if live_lines is not None else []
    tasks: list[asyncio.Task] = []

    async with client.aio.live.connect(model=LIVE_MODEL, config=config) as session:

        async def forward(remote: rtc.Track) -> None:
            """Room audio -> Gemini, and onto the heard track."""
            pos = None
            async for event in rtc.AudioStream(remote, sample_rate=HEAR_RATE, num_channels=1):
                pcm = np.frombuffer(event.frame.data, dtype=np.int16).copy()
                wall = int(now() * HEAR_RATE) - len(pcm)
                # Frames arrive in real time. Follow the wall clock only if we drift.
                if pos is None or abs(wall - pos) > HEAR_RATE // 5:
                    pos = max(wall, 0)
                heard.put(pos, pcm)
                pos += len(pcm)
                await session.send_realtime_input(
                    audio=types.Blob(data=pcm.tobytes(), mime_type=f"audio/pcm;rate={HEAR_RATE}")
                )

        def on_track(remote: rtc.Track, *_args) -> None:
            if remote.kind == rtc.TrackKind.KIND_AUDIO:
                tasks.append(asyncio.create_task(forward(remote)))

        room.on("track_subscribed", on_track)
        for participant in room.remote_participants.values():
            for pub in participant.track_publications.values():
                if pub.track is not None:
                    on_track(pub.track)

        async def speak() -> None:
            """Gemini audio -> room, and onto the spoke track."""
            playhead = 0.0  # when the audio already queued will finish playing
            while True:
                async for msg in session.receive():
                    content = msg.server_content
                    if content is not None:
                        if content.interrupted:
                            source.clear_queue()
                            playhead = now()
                            spoke.cut_after(int(playhead * SPEAK_RATE))
                            transcript.append({"t": round(now(), 2), "who": label, "event": "cut off"})
                        if content.output_transcription and content.output_transcription.text:
                            transcript.append(
                                {"t": round(now(), 2), "who": label, "text": content.output_transcription.text}
                            )
                        if content.input_transcription and content.input_transcription.text:
                            transcript.append(
                                {"t": round(now(), 2), "who": "other", "text": content.input_transcription.text}
                            )
                        for part in (content.model_turn.parts if content.model_turn else None) or []:
                            blob = part.inline_data
                            if blob is None or not blob.data:
                                continue
                            pcm = np.frombuffer(blob.data, dtype=np.int16)
                            start = max(now(), playhead)
                            spoke.put(int(start * SPEAK_RATE), pcm.copy())
                            playhead = start + len(pcm) / SPEAK_RATE
                            await source.capture_frame(
                                rtc.AudioFrame(
                                    data=pcm.tobytes(),
                                    sample_rate=SPEAK_RATE,
                                    num_channels=1,
                                    samples_per_channel=len(pcm),
                                )
                            )

        tasks.append(asyncio.create_task(speak()))
        if opening_cue:
            await session.send_realtime_input(text=opening_cue)

        try:
            await asyncio.sleep(max_seconds)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    total = now()
    await room.disconnect()

    heard_path = out_dir / f"{label}-heard.wav"
    spoke_path = out_dir / f"{label}-spoke.wav"
    transcript_path = out_dir / f"{label}-transcript.json"
    heard.save(heard_path, total)
    spoke.save(spoke_path, total)
    transcript_path.write_text(json.dumps(transcript, ensure_ascii=False, indent=1))
    return CallResult(total, heard_path, spoke_path, transcript_path, transcript)
