"""Manage utterance boundaries and transcription for one connection."""
import asyncio
import logging
from collections.abc import Callable

import numpy as np

from .adapters.contracts import INPUT_FRAME_SAMPLES, INPUT_RATE, Recognizer, VoiceActivityDetector

logger = logging.getLogger(__name__)
VOICE_TIMEOUT = 15
MAX_SAMPLES = 25 * INPUT_RATE
RECOVERY_SILENCE_SAMPLES = round(0.55 * INPUT_RATE)


def _samples(pcm):
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
    samples /= 32768
    return samples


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
        self.held_pcm = None
        self.task = None
        self.preview = None
        self.can_preview = getattr(recognizer, "supports_early_asr", False) is True
        self.speaking = False
        self.speech_samples = 0
        self.quiet_samples = None
        self.revision = 0
        self.transcript = None

    async def _emit(self, state, text=None, **details):
        message = {"type": "voice", "state": state, "capture": self.capture, "revision": self.revision, **details}
        if text is not None:
            message["text"] = text
        try:
            await self.send(message)
        except (ConnectionError, TimeoutError):
            pass

    def _cancel_preview(self):
        if self.preview is not None:
            self.preview[1].cancel()
            self.preview = None

    def _invalidate_recognition(self):
        self._cancel_preview()
        self.revision += 1
        self.transcript = None
        if self.task is not None:
            self.task.cancel()
            self.task = None

    async def start(self, capture, *, hold=False, detector_factory=None):
        self.stop()
        self.capture = capture
        revision = self.revision
        try:
            async with asyncio.timeout(VOICE_TIMEOUT):
                detector = await asyncio.to_thread(detector_factory or self.detector_factory)
        except Exception as exc:
            if revision == self.revision:
                await self._detector_failed(exc)
            return
        if revision != self.revision:
            return
        self.detector = detector
        self.held_pcm = bytearray() if hold else None
        await self._emit("listening")

    def stop(self):
        self._invalidate_recognition()
        self.capture = self.detector = self.held_pcm = None
        self.speaking = False
        self.speech_samples = 0
        self.quiet_samples = None

    async def _detector_failed(self, exc):
        logger.warning("Voice activity detection failed (%s)", type(exc).__name__)
        await self._stop_with_error("语音检测失败，请重新开启麦克风。")

    async def _stop_with_error(self, message):
        capture = self.capture
        self.stop()
        await self._emit("error", message, capture=capture, stopped=True)

    async def commit(self) -> bool:
        """Finish a held recording once. Keep its capture for the subsequent ask."""
        if self.held_pcm is None:
            return False
        if not self.speaking:
            await self._stop_with_error("未检测到语音，请按住说话后再松开。")
        else:
            samples = _samples(self.held_pcm)
            self.detector = self.held_pcm = None
            self.speaking = False
            await self._start_recognition(samples)
        return True

    def take_transcript(self, capture, revision):
        if type(capture) is not int or type(revision) is not int:
            return None
        if capture != self.capture or revision != self.revision:
            return None
        text, self.transcript = self.transcript, None
        return text

    async def receive(self, data):
        if self.detector is None:
            return
        if len(data) != 2 * INPUT_FRAME_SAMPLES:
            raise ValueError("无效麦克风音频帧")
        holding = self.held_pcm is not None
        if holding:
            if len(self.held_pcm) + len(data) > 2 * MAX_SAMPLES:
                await self._stop_with_error("单次录音超过 25 秒，请重新按住说话。")
                return
            self.held_pcm.extend(data)
            # A held recording needs only the first speech onset, never a VAD endpoint.
            if self.speaking:
                return
        block = _samples(data)
        try:
            detected, utterances = self.detector.accept(block)
        except Exception as exc:
            await self._detector_failed(exc)
            return
        if self.quiet_samples is not None:
            # Ignore any completed segments until the current long utterance is over.
            self.quiet_samples = 0 if detected else self.quiet_samples + len(block)
            if not detected:
                quiet = getattr(self.detector, "recovery_silence_samples", None)
                if isinstance(quiet, int):
                    self.quiet_samples = quiet
            if self.quiet_samples >= getattr(self.detector, "end_silence_samples", RECOVERY_SILENCE_SAMPLES):
                self.quiet_samples = None
                await self._emit("listening")
            return
        if (detected or utterances) and not self.speaking:
            self._invalidate_recognition()
            self.speaking = True
            await self._emit("speaking", stopped_turn=self.interrupt_answer())
        if holding:
            return
        if self.speaking:
            pending = getattr(self.detector, "pending_speech_samples", None)
            self.speech_samples = pending if isinstance(pending, int) else self.speech_samples + len(block)
        if detected and self.speech_samples > MAX_SAMPLES:
            self._cancel_preview()
            self.speaking = False
            self.speech_samples = 0
            self.quiet_samples = 0
            await self._emit("error", "单次发言超过 25 秒，请停顿后重试。")
            return
        # At most one speculative decode per utterance, even if the speaker hesitates.
        if self.can_preview and self.speaking and not utterances and self.preview is None:
            early = getattr(self.detector, "early_samples", None)
            if isinstance(early, np.ndarray) and 0 < len(early) <= MAX_SAMPLES:
                self.preview = early, asyncio.create_task(self._preview(early))
        for samples in utterances:
            # Each newly completed utterance supersedes earlier work, even in the same frame.
            if self.task is not None:
                self._invalidate_recognition()
            self.speaking = False
            overlong = max(self.speech_samples, len(samples)) > MAX_SAMPLES
            self.speech_samples = 0
            if overlong:
                self._cancel_preview()
                await self._emit("error", "单次发言超过 25 秒，请停顿后重试。")
                continue
            await self._start_recognition(samples)

    async def _start_recognition(self, samples):
        revision = self.revision
        await self._emit("recognizing")
        if revision == self.revision:
            self.task = asyncio.create_task(self._transcribe(samples, revision))

    async def _preview(self, samples):
        try:
            async with asyncio.timeout(VOICE_TIMEOUT) as deadline:
                text = await self.recognizer.transcribe(samples)
            if not deadline.expired():
                return text
        except Exception as exc:
            logger.warning("Early recognition failed (%s)", type(exc).__name__)

    async def _recognize(self, samples):
        if self.preview is not None:
            early, task = self.preview
            self.preview = None
            if np.array_equal(early, samples):
                # A cancelled preview can fall back. Cancelling this turn still propagates.
                text, = await asyncio.gather(task, return_exceptions=True)
                if isinstance(text, str) and text.strip() and not task.cancelling():
                    return text
            else:
                task.cancel()
        return await self.recognizer.transcribe(samples)

    async def _recognition_error(self, message):
        if self.detector is None:
            # A committed capture cannot keep listening. Don't cancel this error notification.
            self.task = None
            await self._stop_with_error(message)
        else:
            await self._emit("error", message)

    async def _transcribe(self, samples, revision):
        try:
            async with asyncio.timeout(VOICE_TIMEOUT) as deadline:
                text = await self._recognize(samples)
            if deadline.expired():  # Some recognizers return a late result after cancellation.
                raise TimeoutError
            if not isinstance(text, str):
                raise TypeError("识别结果必须为文字")
            text = text.strip()
        except Exception as exc:
            if revision == self.revision:
                logger.warning("Speech recognition failed (%s)", type(exc).__name__)
                await self._recognition_error("语音识别失败，请重试。")
            return
        if revision != self.revision:
            return
        if len(text) > 300:
            await self._recognition_error("转写超过 300 字，请分句提问。")
        elif text:
            self.transcript = text
            await self._emit("transcript", text)
        else:
            await self._recognition_error("未识别到文字，请重新说一遍。")
