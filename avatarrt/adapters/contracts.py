"""Audio formats and contracts shared by the runtime and its adapters."""
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

INPUT_RATE = 16000
INPUT_FRAME_SAMPLES = 512
RATE = 22050
AVATAR_FPS = 25
MEDIA_FRAME_SAMPLES = RATE // AVATAR_FPS
MEDIA_FRAME_BYTES = MEDIA_FRAME_SAMPLES * 2
MAX_PHRASE_SECONDS = 60
MAX_AVATAR_AUDIO_BYTES = RATE * 2 * MAX_PHRASE_SECONDS
MAX_JPEG_BYTES = 512 * 1024
History = tuple[tuple[str, str], ...]
InputSamples = NDArray[np.float32]


class ServiceError(RuntimeError):
    """An adapter failure with a message safe to show the caller."""


class InvalidMedia(ValueError):
    """A media contract violation, reported without upstream payloads."""


class Recognizer(Protocol):
    async def transcribe(self, samples: InputSamples) -> str:
        """Transcribe one complete utterance of mono audio at INPUT_RATE Hz."""
        ...

    def close(self) -> None:
        """Release application-wide recognition resources."""
        ...


class VoiceActivityDetector(Protocol):
    def accept(self, samples: InputSamples) -> tuple[bool, list[InputSamples]]:
        """Consume one input frame and return ongoing speech and completed utterances in order."""
        ...


class Dialogue(Protocol):
    def reply(self, question: str, history: History) -> AsyncIterator[str]: ...


class Speech(Protocol):
    def synthesize(self, text: str) -> AsyncIterator[bytes]:
        """Yield mono signed 16-bit little-endian PCM at RATE Hz."""
        ...


class Avatar(Protocol):
    def render(self, pcm: bytes, start_frame: int) -> AsyncIterator[bytes]:
        """Yield one JPEG per 40 ms of phrase PCM, including a final partial frame."""
        ...


@asynccontextmanager
async def closing_stream(iterator):
    """Close adapters that expose aclose, including async generators."""
    try:
        yield iterator
    finally:
        close = getattr(iterator, "aclose", None)
        if close is not None:
            await close()
