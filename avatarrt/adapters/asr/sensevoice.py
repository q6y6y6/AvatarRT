"""Run SenseVoice on CPU and provision Silero for local voice input."""
import asyncio
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from ..vad.silero import SAMPLE_RATE, VAD_WINDOW_SIZE, create_silero_detector


class LocalVoiceModels:
    def __init__(self, asr_directory, vad_path):
        import numpy as np
        import sherpa_onnx

        model_path = asr_directory / "model.int8.onnx"
        tokens_path = asr_directory / "tokens.txt"
        for path in (model_path, tokens_path, vad_path):
            if not path.is_file():
                raise FileNotFoundError(f"语音模型文件不存在：{path}")

        # The native loader can exit the interpreter on an incompatible ONNX file.
        # Probe the same detector in a child process before the server listens.
        try:
            probe = subprocess.run(
                [sys.executable, "-c",
                 "from avatarrt.adapters.vad.silero import create_silero_detector; "
                 "import sys; create_silero_detector(sys.argv[1])",
                 str(vad_path)],
                capture_output=True,
                text=True,
                timeout=10,
            )
        except subprocess.TimeoutExpired as exc:
            raise ValueError(f"VAD 模型启动检查超时：{vad_path}") from exc
        if probe.returncode:
            reason = probe.stderr.strip() or f"退出码 {probe.returncode}"
            raise ValueError(f"无法加载 Silero VAD 模型 {vad_path}：{reason}")

        self._np = np
        self._vad_path = vad_path
        self._recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(model_path),
            tokens=str(tokens_path),
            language="zh",
            use_itn=True,
            num_threads=2,
            provider="cpu",
        )
        self.window_size = VAD_WINDOW_SIZE
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="avatarrt-asr")

    def detector(self):
        return create_silero_detector(self._vad_path)

    def pcm_samples(self, data):
        return self._np.frombuffer(data, dtype="<i2").astype(self._np.float32) / 32768

    def _decode(self, samples):
        stream = self._recognizer.create_stream()
        stream.accept_waveform(SAMPLE_RATE, samples)
        self._recognizer.decode_stream(stream)
        return stream.result.text.strip()

    async def transcribe(self, samples):
        return await asyncio.get_running_loop().run_in_executor(self._executor, self._decode, samples)

    def close(self):
        self._executor.shutdown(wait=False, cancel_futures=True)
