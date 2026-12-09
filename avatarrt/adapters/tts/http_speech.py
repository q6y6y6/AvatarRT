"""Request phrase-level WAV audio and adapt it to the session PCM format."""
import wave
from collections.abc import AsyncIterator
from io import BytesIO

import aiohttp
import numpy as np
import soxr

from ..contracts import RATE

SPEECH_TIMEOUT = aiohttp.ClientTimeout(total=45, connect=5)
PCM_TIMEOUT = aiohttp.ClientTimeout(total=None, connect=5, sock_read=45)
MAX_WAV_BYTES = 8 * 1024 * 1024
BLOCK_BYTES = (RATE * 40 // 1000) * 2


def wav_to_pcm(data: bytes | bytearray) -> bytes:
    try:
        with wave.open(BytesIO(data), "rb") as wav:
            sample_rate = wav.getframerate()
            if (wav.getnchannels(), wav.getsampwidth()) != (1, 2):
                raise ValueError("需要单声道 PCM16 WAV")
            if not 8000 <= sample_rate <= 192000:
                raise ValueError("采样率超出 8–192 kHz")
            frames = wav.getnframes()
            pcm = wav.readframes(frames)
    except (wave.Error, EOFError) as exc:
        raise ValueError("无法读取 WAV") from exc

    if not frames or len(pcm) != frames * 2:
        raise ValueError("WAV 音频为空或已截断")
    if sample_rate == RATE:
        return pcm
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.int16, copy=False)
    converted = soxr.resample(samples, sample_rate, RATE)
    if not converted.size:
        raise ValueError("WAV 音频过短")
    return converted.astype("<i2", copy=False).tobytes()


async def read_pcm(response):
    try:
        rate = int(response.headers.get("X-PCM-Rate", "0"))
    except ValueError as exc:
        raise RuntimeError("无效的流式 PCM 采样率") from exc
    if response.content_type != "application/octet-stream" or not 8000 <= rate <= 192000:
        raise RuntimeError("语音服务未提供带采样率的单声道 PCM16")
    converter = soxr.ResampleStream(rate, RATE, 1, dtype="int16") if rate != RATE else None
    tail = b""
    size = 0
    async for chunk in response.content.iter_chunked(8192):
        size += len(chunk)
        if size > rate * 2 * 60:
            raise RuntimeError("单个合成句段超过 60 秒")
        data = tail + chunk
        end = len(data) & ~1
        tail = data[end:]
        if end:
            pcm = data[:end]
            if converter:
                pcm = converter.resample_chunk(np.frombuffer(pcm, dtype="<i2")).tobytes()
            if pcm:
                yield pcm
    if not size or tail:
        raise RuntimeError("PCM 音频为空或已截断")
    if converter:
        pcm = converter.resample_chunk(np.empty(0, dtype=np.int16), last=True).tobytes()
        if pcm:
            yield pcm


class HTTPSpeech:
    def __init__(self, client: aiohttp.ClientSession, url: str, model: str, voice: str, audio_format="wav"):
        self.client = client
        self.url = url
        self.model = model
        self.voice = voice
        self.audio_format = audio_format

    async def synthesize(self, text: str) -> AsyncIterator[bytes]:
        request = {
            "input": text, "model": self.model, "voice": self.voice,
            "lang_code": "chinese", "response_format": self.audio_format, "stream": self.audio_format == "pcm",
        }
        data = bytearray()
        try:
            async with self.client.post(self.url, json=request, allow_redirects=False,
                                        timeout=PCM_TIMEOUT if self.audio_format == "pcm" else SPEECH_TIMEOUT) as response:
                if response.status != 200:
                    raise RuntimeError(f"语音合成服务返回 HTTP {response.status}")
                if self.audio_format == "pcm":
                    async for block in read_pcm(response):
                        yield block
                    return
                async for chunk in response.content.iter_chunked(65536):
                    if len(data) + len(chunk) > MAX_WAV_BYTES:
                        raise RuntimeError("语音合成服务返回的 WAV 超过 8 MiB")
                    data.extend(chunk)
        except TimeoutError as exc:
            raise RuntimeError("语音合成服务响应超时，请重试") from exc
        except aiohttp.ClientError as exc:
            raise RuntimeError("语音合成服务连接中断或不可用，请重试") from exc

        try:
            pcm = wav_to_pcm(data)
        except ValueError as exc:
            raise RuntimeError(f"语音合成服务返回无效音频：{exc}") from exc
        for start in range(0, len(pcm), BLOCK_BYTES):
            yield pcm[start:start + BLOCK_BYTES]
