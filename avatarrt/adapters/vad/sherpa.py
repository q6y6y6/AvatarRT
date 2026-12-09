"""Detect speech and return complete utterances through sherpa-onnx."""
import subprocess
import sys

import numpy as np

from ..contracts import INPUT_RATE, InputSamples

END_SILENCE_SECONDS = 0.55
WINDOW_SIZES = {"silero": 512, "ten": 256}


class SherpaVAD:
    def __init__(self, vad_path, model="silero", *, onset_ms=200):
        import sherpa_onnx

        config = sherpa_onnx.VadModelConfig()
        config.sample_rate = INPUT_RATE
        self.window = WINDOW_SIZES[model]
        settings = getattr(config, f"{model}_vad")
        settings.model = str(vad_path)
        settings.window_size = self.window
        settings.min_silence_duration = END_SILENCE_SECONDS
        settings.min_speech_duration = onset_ms / 1000
        settings.max_speech_duration = 30
        self._detector = sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=35)

    def accept(self, samples: InputSamples) -> tuple[bool, list[InputSamples]]:
        detector = self._detector
        for start in range(0, len(samples), self.window):
            detector.accept_waveform(samples[start:start + self.window])
        utterances = []
        while not detector.empty():
            utterances.append(np.asarray(detector.front.samples, dtype=np.float32))
            detector.pop()
        return detector.is_speech_detected(), utterances


def validate_vad_model(vad_path, model):
    if not vad_path.is_file():
        raise FileNotFoundError(f"语音模型文件不存在：{vad_path}")

    # The native loader can exit the interpreter on an incompatible ONNX file.
    try:
        probe = subprocess.run(
            [sys.executable, "-c",
             "from avatarrt.adapters.vad.sherpa import SherpaVAD; "
             "import sys; SherpaVAD(*sys.argv[1:])",
             str(vad_path), model],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f"VAD 模型启动检查超时：{vad_path}") from exc
    if probe.returncode:
        reason = probe.stderr.strip() or f"退出码 {probe.returncode}"
        raise ValueError(f"无法加载 {model} VAD 模型 {vad_path}：{reason}")
