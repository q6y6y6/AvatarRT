import asyncio
import unittest
from unittest.mock import patch

import numpy as np

from avatarrt.adapters.contracts import INPUT_FRAME_SAMPLES
from avatarrt.voice_input import VoiceInput

SPEECH = b"\x01\x00" * INPUT_FRAME_SAMPLES
SILENCE = b"\x00\x00" * INPUT_FRAME_SAMPLES
BACKGROUND = b"\x02\x00" * INPUT_FRAME_SAMPLES


class Detector:
    def __init__(self):
        self.speech = None

    def accept(self, samples):
        if samples[0] == 1 / 32768:
            self.speech = samples
            return True, []
        speech, self.speech = self.speech, None
        return False, [speech] if speech is not None else []


class RecognitionFixture:
    async def transcribe(self, samples):
        return "识别结果"


class VoiceInputTests(unittest.IsolatedAsyncioTestCase):
    async def setup_capture(self, recognizer, detector_factory=Detector):
        self.messages = []

        async def send(message):
            self.messages.append(message)

        capture = VoiceInput(recognizer, detector_factory, send)
        await capture.start(1)
        self.addCleanup(capture.stop)
        return capture

    async def speak(self, capture):
        await capture.receive(SPEECH)
        await capture.receive(SILENCE)

    async def test_transcribes_two_separate_utterances(self):
        capture = await self.setup_capture(RecognitionFixture())
        for _ in range(2):
            await self.speak(capture)
            await capture.task
        self.assertEqual(
            [message["state"] for message in self.messages],
            ["listening", "speaking", "recognizing", "transcript",
             "speaking", "recognizing", "transcript"],
        )

    async def test_blank_transcript_recovers_on_same_capture(self):
        class Recognizer:
            results = iter(["  \t", " 下一句 "])

            async def transcribe(self, samples):
                return next(self.results)

        capture = await self.setup_capture(Recognizer())
        await self.speak(capture)
        await capture.task
        self.assertEqual(self.messages[-1]["state"], "error")
        await self.speak(capture)
        await capture.task
        self.assertEqual(capture.take_transcript(1, capture.revision), "下一句")

    async def test_discard_late_transcript_after_stop_and_restart(self):
        started, release = asyncio.Event(), asyncio.Event()

        class DelayedRecognizer:
            async def transcribe(self, samples):
                started.set()
                try:
                    await release.wait()
                except asyncio.CancelledError:
                    return "过期结果"
                return "正常结果"

        capture = await self.setup_capture(DelayedRecognizer())
        await self.speak(capture)
        old_task = capture.task
        await asyncio.wait_for(started.wait(), 1)
        capture.stop()
        await capture.start(2)
        await old_task
        self.assertFalse(any(message["state"] == "transcript" for message in self.messages))
        release.set()
        await self.speak(capture)
        await capture.task
        message = self.messages[-1]
        self.assertEqual((message["state"], message["capture"], message["text"]),
                         ("transcript", 2, "正常结果"))
        self.assertEqual(capture.take_transcript(2, message["revision"]), "正常结果")
        self.assertIsNone(capture.take_transcript(2, message["revision"]))

    async def test_speech_onset_interrupts_then_text_discards_current_utterance(self):
        capture = await self.setup_capture(RecognitionFixture())
        capture.interrupt_answer = lambda: 7
        await capture.receive(SPEECH)
        self.assertEqual(self.messages[-1]["stopped_turn"], 7)
        capture.supersede_with_text(8)
        await capture.receive(SILENCE)
        self.assertEqual(self.messages[-1]["state"], "listening")
        self.assertIsNone(capture.task)
        await self.speak(capture)
        await capture.task
        self.assertEqual(self.messages[-1]["manual_turn"], 8)
        self.assertEqual(self.messages[-1]["state"], "transcript")

    async def test_overlong_speech_recovers_after_nonspeech_background(self):
        capture = await self.setup_capture(RecognitionFixture())
        with patch.multiple("avatarrt.voice_input", MAX_SAMPLES=2 * INPUT_FRAME_SAMPLES,
                            RECOVERY_SILENCE_SAMPLES=2 * INPUT_FRAME_SAMPLES):
            for _ in range(4):
                await capture.receive(SPEECH)
            self.assertEqual(self.messages[-1]["state"], "error")
            await capture.receive(BACKGROUND)
            await capture.receive(SPEECH)
            self.assertEqual(self.messages[-1]["state"], "error")
            for _ in range(2):
                await capture.receive(BACKGROUND)
            self.assertEqual(self.messages[-1]["state"], "listening")
            await self.speak(capture)
            await capture.task
            self.assertEqual(self.messages[-1]["state"], "transcript")

    async def test_detector_can_change_without_changing_recognizer(self):
        completed = []

        class AlternateDetector:
            def accept(self, samples):
                np.testing.assert_array_equal(samples, np.full(INPUT_FRAME_SAMPLES, 1 / 32768,
                                                             dtype=np.float32))
                return False, [samples, samples * 2]

        class RecordingRecognizer(RecognitionFixture):
            async def transcribe(self, samples):
                completed.append(float(samples[0]))
                return await super().transcribe(samples)

        capture = await self.setup_capture(RecordingRecognizer(), AlternateDetector)
        capture.interrupt_answer = lambda: 7
        await capture.receive(SPEECH)
        await capture.task
        self.assertEqual(completed, [2 / 32768])
        self.assertEqual(self.messages[1]["stopped_turn"], 7)
        self.assertEqual(self.messages[-1]["text"], "识别结果")
