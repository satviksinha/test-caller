"""Join a LiveKit room and play a short tone. The first proof that audio gets out."""

import numpy as np
from livekit import rtc

SAMPLE_RATE = 48000
FRAME_MS = 20


async def play_tone(url: str, token: str, seconds: int = 3, freq_hz: int = 440) -> dict:
    room = rtc.Room()
    await room.connect(url, token)
    try:
        others = [p.identity for p in room.remote_participants.values()]
        source = rtc.AudioSource(SAMPLE_RATE, 1)
        track = rtc.LocalAudioTrack.create_audio_track("caller", source)
        options = rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE)
        await room.local_participant.publish_track(track, options)

        samples = SAMPLE_RATE * FRAME_MS // 1000
        t = 0
        for _ in range(seconds * 1000 // FRAME_MS):
            frame = rtc.AudioFrame.create(SAMPLE_RATE, 1, samples)
            n = np.arange(t, t + samples)
            wave = (0.3 * 32767 * np.sin(2 * np.pi * freq_hz * n / SAMPLE_RATE)).astype(np.int16)
            np.copyto(np.frombuffer(frame.data, dtype=np.int16), wave)
            await source.capture_frame(frame)
            t += samples
        await source.wait_for_playout()
        return {"room": room.name, "identity": room.local_participant.identity, "others": others, "seconds": seconds}
    finally:
        await room.disconnect()
