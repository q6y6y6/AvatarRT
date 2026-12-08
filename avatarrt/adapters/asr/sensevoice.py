"""Transcribe utterances on CPU with SenseVoice."""
import asyncio
from concurrent.futures import ThreadPoolExecutor

from ..contracts import INPUT_RATE, InputSamples


class SenseVoice:
    def __init__(self, asr_directory):
        import sherpa_onnx

        model_path = asr_directory / "model.int8.onnx"
        tokens_path = asr_directory / "tokens.txt"
        for path in (model_path, tokens_path):
            if not path.is_file():
                raise FileNotFoundError(f"语音模型文件不存在：{path}")

        self._recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(model_path),
            tokens=str(tokens_path),
            language="zh",
            use_itn=True,
            num_threads=2,
            provider="cpu",
        )
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="avatarrt-asr")

    def _decode(self, samples: InputSamples) -> str:
        stream = self._recognizer.create_stream()
        stream.accept_waveform(INPUT_RATE, samples)
        self._recognizer.decode_stream(stream)
        return stream.result.text.strip()

    async def transcribe(self, samples: InputSamples) -> str:
        return await asyncio.get_running_loop().run_in_executor(self._executor, self._decode, samples)

    def close(self):
        self._executor.shutdown(wait=False, cancel_futures=True)
