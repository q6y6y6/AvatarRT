"""Continuous 16 kHz input, utterance detection, and local transcription."""
import asyncio
import logging
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger(__name__)
SAMPLE_RATE = 16000
MAX_SAMPLES = 25 * SAMPLE_RATE
END_SILENCE_SECONDS = 0.55
VAD_WINDOW_SIZE = 512


def create_silero_detector(vad_path):
    import sherpa_onnx

    config = sherpa_onnx.VadModelConfig()
    config.sample_rate = SAMPLE_RATE
    config.silero_vad.model = str(vad_path)
    config.silero_vad.window_size = VAD_WINDOW_SIZE
    config.silero_vad.min_silence_duration = END_SILENCE_SECONDS
    config.silero_vad.min_speech_duration = 0.2
    config.silero_vad.max_speech_duration = 30
    return sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=35)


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
                 "from avatarrt.voice import create_silero_detector; "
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


class VoiceInput:
    """Owns the detector and the current recognition task for one connection."""

    def __init__(self, models, send, interrupt_answer=lambda: None):
        self.models = models
        self.send = send
        self.interrupt_answer = interrupt_answer
        self.capture = None
        self.detector = None
        self.task = None
        self.speaking = False
        self.speech_samples = 0
        self.quiet_samples = None
        self.revision = 0
        self.manual_turn = 0
        self.skip_utterance = False
        self.transcript = None

    async def _emit(self, state, text=None, **details):
        message = dict(type="voice", state=state, capture=self.capture,
                       revision=self.revision, manual_turn=self.manual_turn, **details)
        if text is not None:
            message["text"] = text
        try:
            await self.send(message)
        except ConnectionError:
            pass

    def _invalidate_recognition(self):
        self.revision += 1
        self.transcript = None
        if self.task is not None:
            self.task.cancel()
            self.task = None

    async def start(self, capture):
        self.stop()
        self.capture = capture
        self.detector = self.models.detector()
        await self._emit("listening")

    def stop(self):
        self._invalidate_recognition()
        self.capture = self.detector = None
        self.speaking = False
        self.skip_utterance = False
        self.speech_samples = 0
        self.quiet_samples = None

    def supersede_with_text(self, turn):
        self.manual_turn = turn
        self.skip_utterance = self.speaking
        self._invalidate_recognition()

    def take_transcript(self, capture, revision):
        if capture != self.capture or revision != self.revision:
            return None
        text, self.transcript = self.transcript, None
        return text

    async def receive(self, data):
        if self.detector is None:
            return
        if len(data) != 2 * self.models.window_size:
            raise ValueError("无效麦克风音频帧")
        block = self.models.pcm_samples(data)
        self.detector.accept_waveform(block)
        detected = self.detector.is_speech_detected()
        if self.quiet_samples is not None:
            # Ignore the rest of an overlong utterance, including native VAD splits.
            while not self.detector.empty():
                self.detector.pop()
            self.quiet_samples = 0 if detected else self.quiet_samples + len(block)
            if self.quiet_samples >= SAMPLE_RATE * END_SILENCE_SECONDS:
                self.quiet_samples = None
                await self._emit("listening")
            return
        if detected and not self.speaking:
            self._invalidate_recognition()
            self.speaking = True
            await self._emit("speaking", stopped_turn=self.interrupt_answer())
        if self.speaking:
            self.speech_samples += self.models.window_size
        if detected and self.speech_samples > MAX_SAMPLES:
            self.speaking = self.skip_utterance = False
            self.speech_samples = 0
            self.quiet_samples = 0
            await self._emit("error", "单次发言超过 25 秒，请停顿后重试。")
            return
        while not self.detector.empty():
            samples = self.detector.front.samples
            self.detector.pop()
            self.speaking = False
            overlong = max(self.speech_samples, len(samples)) > MAX_SAMPLES
            self.speech_samples = 0
            if self.skip_utterance:
                self.skip_utterance = False
                await self._emit("listening")
                continue
            if overlong:
                await self._emit("error", "单次发言超过 25 秒，请停顿后重试。")
                continue
            await self._emit("recognizing")
            self.task = asyncio.create_task(self._transcribe(samples, self.revision))

    async def _transcribe(self, samples, revision):
        try:
            text = await self.models.transcribe(samples)
        except Exception:
            logger.exception("Speech recognition failed")
            if revision == self.revision:
                await self._emit("error", "语音识别失败，请重试。")
            return
        if revision != self.revision:
            return
        if len(text) > 300:
            await self._emit("error", "转写超过 300 字，请分句提问。")
        elif text:
            self.transcript = text
            await self._emit("transcript", text)
        else:
            await self._emit("error", "未识别到文字，请重新说一遍。")
