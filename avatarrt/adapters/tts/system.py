"""Generate speech with the installed system TTS backend."""
import asyncio
import shutil
import sys
import tempfile
import wave
from collections.abc import AsyncIterator
from pathlib import Path

from ..contracts import RATE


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
