"""Detect speech and return complete utterances through Silero."""
import subprocess
import sys

import numpy as np

from ..contracts import INPUT_RATE, InputSamples

END_SILENCE_SECONDS = 0.55
VAD_WINDOW_SIZE = 512


class Silero:
    def __init__(self, vad_path):
        import sherpa_onnx

        config = sherpa_onnx.VadModelConfig()
        config.sample_rate = INPUT_RATE
        config.silero_vad.model = str(vad_path)
        config.silero_vad.window_size = VAD_WINDOW_SIZE
        config.silero_vad.min_silence_duration = END_SILENCE_SECONDS
        config.silero_vad.min_speech_duration = 0.2
        config.silero_vad.max_speech_duration = 30
        self._detector = sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=35)

    def accept(self, samples: InputSamples) -> tuple[bool, list[InputSamples]]:
        detector = self._detector
        detector.accept_waveform(samples)
        utterances = []
        while not detector.empty():
            utterances.append(np.asarray(detector.front.samples, dtype=np.float32))
            detector.pop()
        return detector.is_speech_detected(), utterances


def validate_silero_model(vad_path):
    if not vad_path.is_file():
        raise FileNotFoundError(f"语音模型文件不存在：{vad_path}")

    # The native loader can exit the interpreter on an incompatible ONNX file.
    try:
        probe = subprocess.run(
            [sys.executable, "-c",
             "from avatarrt.adapters.vad.silero import Silero; "
             "import sys; Silero(sys.argv[1])",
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
