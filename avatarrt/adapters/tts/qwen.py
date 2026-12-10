import wave
from io import BytesIO
import numpy as np


class QwenSpeech:
    def __init__(self, directory):
        import torch
        from faster_qwen3_tts import FasterQwen3TTS

        self.engine = FasterQwen3TTS.from_pretrained(str(directory), device="cuda",
                                                     dtype=torch.bfloat16, max_seq_len=1024)

    def chunks(self, text, voice, cancelled):
        stream = self.engine.generate_custom_voice_streaming(
            text=text, language="Chinese", speaker=voice, chunk_size=12,
            max_new_tokens=768, non_streaming_mode=True)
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
