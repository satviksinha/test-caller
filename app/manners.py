"""Ways of speaking. Each one is a difficult habit a real caller might have.

These are done in code, not by asking the model nicely. A live voice model is
polite by training: told to interrupt, it still waits its turn. So the caller's
hearing and voice are changed around the model instead.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Manner:
    key: str
    label: str
    what: str  # shown on the page
    brief: str = ""  # added to the caller's instructions
    interrupt_after: float | None = None  # cut in once the agent has spoken this long
    reply_pause: float = 0.0  # sit silent this long before each reply
    gain: float = 1.0  # how loud the caller is
    muffle: int = 0  # moving-average width in samples; blurs consonants

    def shape(self, pcm: np.ndarray) -> np.ndarray:
        """Apply this manner's voice to outgoing audio."""
        if self.gain == 1.0 and not self.muffle:
            return pcm
        out = pcm.astype(np.float32)
        if self.muffle:
            out = np.convolve(out, np.ones(self.muffle, dtype=np.float32) / self.muffle, mode="same")
        return (out * self.gain).astype(np.int16)


MANNERS = {
    m.key: m
    for m in [
        Manner("plain", "Speaks normally", "Waits their turn and speaks clearly."),
        Manner(
            "interrupts", "Interrupts",
            "Stops listening a couple of seconds into each of the agent's replies and talks over it.",
            brief=(
                " You are impatient and you cut people off. What you hear will often stop mid-sentence. "
                "When that happens, never wait and never ask them to repeat: jump straight in with what you want, "
                "or push back on what they started to say. Keep each interjection to one short sentence."
            ),
            interrupt_after=2.2,
        ),
        Manner(
            "mumbles", "Mumbles",
            "Speaks at a fifth of normal volume with blurred consonants.",
            brief=" You speak quietly and briefly. If asked to repeat yourself, say the same thing again in the same way.",
            gain=0.2, muffle=9,
        ),
        Manner(
            "pauses", "Pauses before answering",
            "Stays silent for five seconds before every reply, and does not listen while thinking.",
            brief=" You think slowly. Your answers are short once they come.",
            reply_pause=5.0,
        ),
    ]
}


def describe_all() -> list[dict]:
    return [{"key": m.key, "label": m.label, "what": m.what} for m in MANNERS.values()]
