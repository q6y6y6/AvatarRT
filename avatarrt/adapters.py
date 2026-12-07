"""Replaceable dialogue, speech and avatar adapters for the local demo."""
import asyncio
import math
import shutil
import struct
import sys
import tempfile
import wave
from collections.abc import AsyncIterator
from pathlib import Path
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


class Scripted:
    async def reply(self, question: str, history: History) -> AsyncIterator[str]:
        yield "你好，我是 Avatar RT。"
        yield "你可以在我说话时打断我，也可以直接提出下一个问题。"


class Echo:
    async def reply(self, question: str, history: History) -> AsyncIterator[str]:
        yield f"你说的是，{question}"
        if history:
            yield f"上次你说的是，{history[-1][0]}"


class LocalSpeech:
    async def synthesize(self, text: str) -> AsyncIterator[bytes]:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "speech.wav"
            if sys.platform == "darwin":
                args = ["say", "-v", "Tingting", "--file-format=WAVE",
                        f"--data-format=LEI16@{RATE}", "-o", str(output), "-f", "-"]
            elif shutil.which("espeak-ng"):
                args = ["espeak-ng", "-v", "cmn", "-w", str(output), "--stdin"]
            else:
                raise RuntimeError("需要 macOS 中文系统语音或 espeak-ng。")
            proc = await asyncio.create_subprocess_exec(
                *args, stdin=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
            try:
                _, error = await asyncio.wait_for(proc.communicate(text.encode()), 30)
            finally:
                if proc.returncode is None:
                    proc.kill()
                    await proc.wait()
            if proc.returncode:
                raise RuntimeError(error.decode(errors="replace")[:240] or "语音合成失败")
            with wave.open(str(output), "rb") as wav:
                if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, RATE):
                    raise ValueError("语音格式与输出契约不符")
                if not wav.getnframes():
                    raise ValueError("语音为空，请检查系统语音权限和中文音色")
                while pcm := wav.readframes(882):
                    yield pcm


class EnergyMouth:
    def mouth(self, pcm: bytes) -> float:
        energy = sum(x*x for (x,) in struct.iter_unpack("<h", pcm))
        return min(1.0, math.sqrt(energy / (len(pcm) // 2)) / 3500)
