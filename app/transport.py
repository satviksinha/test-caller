"""How the caller's audio reaches the agent under test.

The caller only needs three things from a transport: the audio it hears, a way
to speak, and a way to stop speaking at once. LiveKit is the first transport. A
phone line or a raw web socket would be another class with the same methods.
"""

import asyncio
import time
from typing import AsyncIterator, Protocol

import numpy as np
from livekit import rtc

HEAR_RATE = 16000  # what Gemini's live API takes in
SPEAK_RATE = 24000  # what it sends back


class Transport(Protocol):
    async def connect(self) -> None: ...
    def heard(self) -> AsyncIterator[tuple[float, np.ndarray]]:
        """Everything the other side says: (time.monotonic() when it arrived, 16 kHz mono int16 chunk)."""
        ...
    async def speak(self, pcm: np.ndarray) -> None:
        """Queue 24 kHz mono int16 audio to be played to the other side."""
        ...
    def stop_speaking(self) -> None:
        """Drop audio that is queued but not yet played."""
        ...
    def other_side_left(self) -> bool: ...
    async def close(self) -> None: ...


class LiveKitTransport:
    def __init__(self, url: str, token: str, label: str = "caller") -> None:
        self.url, self.token, self.label = url, token, label
        self.room = rtc.Room()
        self._source = rtc.AudioSource(SPEAK_RATE, 1, queue_size_ms=60_000)
        self._queue: asyncio.Queue[tuple[float, np.ndarray]] = asyncio.Queue()
        self._readers: list[asyncio.Task] = []
        self._reading: set[str] = set()
        self._seen_other = False

    async def connect(self) -> None:
        self.room.on("track_subscribed", self._on_track)
        self.room.on("participant_connected", lambda _p: setattr(self, "_seen_other", True))
        await self.room.connect(self.url, self.token)
        track = rtc.LocalAudioTrack.create_audio_track(self.label, self._source)
        await self.room.local_participant.publish_track(
            track, rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE)
        )
        for participant in self.room.remote_participants.values():
            self._seen_other = True
            for pub in participant.track_publications.values():
                if pub.track is not None:
                    self._on_track(pub.track)

    def _on_track(self, track: rtc.Track, *_args) -> None:
        # A track already in the room when we join is announced twice: once by the
        # event and once by our own sweep. Reading it twice doubles every frame.
        if track.kind == rtc.TrackKind.KIND_AUDIO and track.sid not in self._reading:
            self._reading.add(track.sid)
            self._seen_other = True
            self._readers.append(asyncio.create_task(self._read(track)))

    async def _read(self, track: rtc.Track) -> None:
        async for event in rtc.AudioStream(track, sample_rate=HEAR_RATE, num_channels=1):
            # Stamp on arrival, so a backlog read later still lands at the right time.
            self._queue.put_nowait((time.monotonic(), np.frombuffer(event.frame.data, dtype=np.int16).copy()))

    async def heard(self) -> AsyncIterator[tuple[float, np.ndarray]]:
        while True:
            yield await self._queue.get()

    async def speak(self, pcm: np.ndarray) -> None:
        await self._source.capture_frame(
            rtc.AudioFrame(data=pcm.tobytes(), sample_rate=SPEAK_RATE, num_channels=1, samples_per_channel=len(pcm))
        )

    def stop_speaking(self) -> None:
        self._source.clear_queue()

    def other_side_left(self) -> bool:
        return self._seen_other and not self.room.remote_participants

    async def close(self) -> None:
        for task in self._readers:
            task.cancel()
        await asyncio.gather(*self._readers, return_exceptions=True)
        await self.room.disconnect()
