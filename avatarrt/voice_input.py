"""Manage utterance boundaries and transcription for one connection."""
import asyncio
import logging
from collections.abc import Callable

import numpy as np

from .adapters.contracts import INPUT_FRAME_SAMPLES, INPUT_RATE, Recognizer, VoiceActivityDetector

logger = logging.getLogger(__name__)
MAX_SAMPLES = 25 * INPUT_RATE
RECOVERY_SILENCE_SAMPLES = round(0.55 * INPUT_RATE)


class VoiceInput:
    """Owns the detector and the current recognition task for one connection."""

    def __init__(self, recognizer: Recognizer, detector_factory: Callable[[], VoiceActivityDetector],
                 send, interrupt_answer=lambda: None):
        self.recognizer = recognizer
        self.detector_factory = detector_factory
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
        self.detector = self.detector_factory()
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
        if len(data) != 2 * INPUT_FRAME_SAMPLES:
            raise ValueError("无效麦克风音频帧")
        block = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768
        detected, utterances = self.detector.accept(block)
        if self.quiet_samples is not None:
            # Ignore any completed segments until the current long utterance is over.
            self.quiet_samples = 0 if detected else self.quiet_samples + len(block)
            if self.quiet_samples >= RECOVERY_SILENCE_SAMPLES:
                self.quiet_samples = None
                await self._emit("listening")
            return
        if (detected or utterances) and not self.speaking:
            self._invalidate_recognition()
            self.speaking = True
            await self._emit("speaking", stopped_turn=self.interrupt_answer())
        if self.speaking:
            self.speech_samples += len(block)
        if detected and self.speech_samples > MAX_SAMPLES:
            self.speaking = self.skip_utterance = False
            self.speech_samples = 0
            self.quiet_samples = 0
            await self._emit("error", "单次发言超过 25 秒，请停顿后重试。")
            return
        for samples in utterances:
            # Each newly completed utterance supersedes earlier work, even in the same frame.
            if self.task is not None:
                self._invalidate_recognition()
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
            text = (await self.recognizer.transcribe(samples)).strip()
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
