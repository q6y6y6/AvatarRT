"""Detect speech and return complete utterances through sherpa-onnx."""
import logging
import subprocess
import sys

import numpy as np

from ..contracts import INPUT_RATE, InputSamples

logger = logging.getLogger(__name__)
PAUSE_OPTIONS_MS = (390, 550, 870)
BUFFER_SECONDS = 35
# Leave room for the onset window and pre-roll before Sherpa grows its ring buffer.
MAX_ACTIVE_SAMPLES = (BUFFER_SECONDS - 1) * INPUT_RATE
# Six 32 ms Silero frames earlier, keeping candidate boundaries sample-aligned.
PREVIEW_LEAD_MS = 192
WINDOW_SIZES = {"silero": 512, "ten": 256}


class SherpaVAD:
    def __init__(self, vad_path, model="silero", *, onset_ms=200, early_asr=False, pause_ms=550):
        import sherpa_onnx

        if early_asr and model != "silero":
            raise ValueError("提前识别仅支持 Silero")
        if type(pause_ms) is not int or pause_ms not in PAUSE_OPTIONS_MS:
            raise ValueError("无效的句尾等待时长")
        self.end_silence_samples = pause_ms * INPUT_RATE // 1000
        self.window = WINDOW_SIZES[model]
        self._position = 0
        self._active_samples = 0
        self._tail: list[InputSamples] = []
        self._onset_samples = onset_ms * INPUT_RATE // 1000
        self.recovery_silence_samples = None

        def load(silence):
            config = sherpa_onnx.VadModelConfig()
            config.sample_rate = INPUT_RATE
            settings = getattr(config, f"{model}_vad")
            settings.model = str(vad_path)
            settings.window_size = self.window
            settings.min_silence_duration = silence
            settings.min_speech_duration = onset_ms / 1000
            settings.max_speech_duration = 30
            return sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=BUFFER_SECONDS)

        self._detector = load(pause_ms / 1000)
        self.early_samples = None
        self._shadow = None
        if early_asr:
            try:
                self._shadow = load((pause_ms - PREVIEW_LEAD_MS) / 1000)
            except Exception as exc:
                logger.warning("Early VAD unavailable (%s)", type(exc).__name__)

    @property
    def pending_speech_samples(self) -> int:
        # The native speech flag stays active while it waits for trailing silence.
        # Once a segment is delivered its actual samples determine the duration.
        return max(0, self._active_samples - self.end_silence_samples)

    def _feed(self, detector, samples):
        for start in range(0, len(samples), self.window):
            detector.accept_waveform(samples[start:start + self.window])

    def _restart(self, detector):
        # Prime the fresh VAD with real context so the reset cannot end an utterance.
        detector.reset()
        for samples in self._tail:
            self._feed(detector, samples)
        while not detector.empty():
            detector.pop()

    def _detect_early(self, samples, reset):
        try:
            if reset:
                self._restart(self._shadow)
            else:
                self._shadow.accept_waveform(samples)
                if not self._shadow.empty():
                    early = np.asarray(self._shadow.front.samples, dtype=np.float32)
                    self._shadow.pop()
                    return early
        except Exception as exc:
            logger.warning("Early VAD disabled (%s)", type(exc).__name__)
            self._shadow = None

    def accept(self, samples: InputSamples) -> tuple[bool, list[InputSamples]]:
        detector = self._detector
        self._feed(detector, samples)
        self._position += len(samples)
        self.recovery_silence_samples = None
        utterances = []
        while not detector.empty():
            segment = detector.front
            pcm = np.asarray(segment.samples, dtype=np.float32)
            utterances.append(pcm)
            quiet = self._position - segment.start - len(pcm)
            # After a shortened native endpoint, new speech takes an onset window
            # to become detectable. Do not count those samples as silence yet.
            if quiet < self.end_silence_samples:
                quiet -= self._onset_samples
            self.recovery_silence_samples = quiet
            detector.pop()
        active = detector.is_speech_detected()
        self._active_samples = self._active_samples + len(samples) if active and not utterances else 0
        if self._active_samples == 0:
            self._tail.clear()
        elif self._active_samples > MAX_ACTIVE_SAMPLES - INPUT_RATE:
            self._tail.append(samples.copy())
        reset = self._active_samples >= MAX_ACTIVE_SAMPLES
        if reset:
            self._restart(detector)
            self._position = self._active_samples = sum(map(len, self._tail))
            self.recovery_silence_samples = -self._onset_samples
            active = detector.is_speech_detected()
        if self._shadow is not None:
            self.early_samples = self._detect_early(samples, reset)
        if reset:
            self._tail.clear()
        return active, utterances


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
