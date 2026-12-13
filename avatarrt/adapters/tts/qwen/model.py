import logging
import wave
from io import BytesIO
import numpy as np

from ...contracts import MAX_PHRASE_SECONDS

# Qwen3-TTS 12 Hz emits 1920 samples at 24 kHz per codec step.
STEP_MS = 80
logger = logging.getLogger(__name__)


class SpeechLimitExceeded(ValueError):
    """A missing end-of-speech token must not occupy the worker for a full minute."""


class QwenSpeech:
    def __init__(self, directory):
        import torch
        from faster_qwen3_tts import FasterQwen3TTS

        self.engine = FasterQwen3TTS.from_pretrained(str(directory), device="cuda",
                                                     dtype=torch.bfloat16, max_seq_len=1024)

    def chunks(self, text, voice, cancelled):
        # Allow pauses and slow speech, with a floor for greetings. Request one
        # extra step to distinguish a natural stop at the limit from truncation.
        limit = min(MAX_PHRASE_SECONDS * 1000 // STEP_MS, max(55, 25 + 7 * len(text.strip())))
        emitted = 0
        stream = self.engine.generate_custom_voice_streaming(
            text=text, language="Chinese", speaker=voice, chunk_size=12,
            max_new_tokens=limit + 1, non_streaming_mode=True)
        rate = None
        try:
            for pcm, chunk_rate, _ in stream:
                if cancelled.is_set():
                    return
                if rate is None:
                    rate = chunk_rate
                if rate != chunk_rate:
                    raise ValueError("模型在同一句中改变了采样率")
                if len(pcm):
                    samples = np.asarray(pcm).reshape(-1)
                    emitted += samples.size
                    if emitted * 1000 > limit * STEP_MS * rate:
                        logger.warning("Qwen3-TTS speech duration limit exceeded (%d ms)", limit * STEP_MS)
                        raise SpeechLimitExceeded("单句合成时长异常，请重试")
                    yield np.rint(np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes(), rate
        finally:
            stream.close()

    def synthesize(self, text, voice, cancelled):
        output = BytesIO()
        chunks = self.chunks(text, voice, cancelled)
        first = next(chunks, None)
        if first is None:
            if cancelled.is_set():
                return b""
            raise ValueError("模型未返回语音")
        try:
            with wave.open(output, "wb") as wav:
                wav.setparams((1, 2, first[1], 0, "NONE", "not compressed"))
                wav.writeframesraw(first[0])
                for pcm, _ in chunks:
                    wav.writeframesraw(pcm)
        finally:
            chunks.close()
        return output.getvalue()
