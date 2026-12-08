"""Contracts for dialogue, generated speech, and avatar adapters."""
from collections.abc import AsyncIterator
from typing import Protocol

RATE = 22050
History = tuple[tuple[str, str], ...]


class Dialogue(Protocol):
    def reply(self, question: str, history: History) -> AsyncIterator[str]: ...


class Speech(Protocol):
    def synthesize(self, text: str) -> AsyncIterator[bytes]:
        """Yield mono signed 16-bit little-endian PCM at RATE Hz."""
        ...


class Avatar(Protocol):
    def mouth(self, pcm: bytes) -> float:
        """Return mouth openness from 0 to 1 for this PCM block."""
        ...
