"""Audio formats and contracts shared by the runtime and its adapters."""
from collections.abc import AsyncIterator
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

INPUT_RATE = 16000
INPUT_FRAME_SAMPLES = 512
RATE = 22050
History = tuple[tuple[str, str], ...]
InputSamples = NDArray[np.float32]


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
    def mouth(self, pcm: bytes) -> float:
        """Return mouth openness from 0 to 1 for this PCM block."""
        ...
