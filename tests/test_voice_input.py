import asyncio
import unittest
from collections import deque
from types import SimpleNamespace
from unittest.mock import patch

from avatarrt.voice_input import VoiceInput


class Detector:
    def __init__(self):
        self.speaking = False
        self.segments = deque()

    def accept_waveform(self, data):
        if data == [1]:
            self.speaking = True
        elif self.speaking:
            self.speaking = False
            self.segments.append(SimpleNamespace(samples=[1]))

    def is_speech_detected(self):
        return self.speaking

    def empty(self):
        return not self.segments

    @property
    def front(self):
        return self.segments[0]

    def pop(self):
        self.segments.popleft()


class Models:
    window_size = 1

    def detector(self):
        return Detector()

    def pcm_samples(self, data):
        return [data[0]]

    async def transcribe(self, samples):
        return "识别结果"


class VoiceInputTests(unittest.IsolatedAsyncioTestCase):
    async def setup_capture(self, models):
        self.messages = []

        async def send(message):
            self.messages.append(message)

        capture = VoiceInput(models, send)
        await capture.start(1)
        self.addCleanup(capture.stop)
        return capture

    async def speak(self, capture):
        await capture.receive(b"\x01\x00")
        await capture.receive(b"\x00\x00")

    async def test_transcribes_two_separate_utterances(self):
        capture = await self.setup_capture(Models())
        for _ in range(2):
            await self.speak(capture)
            await capture.task
        self.assertEqual(
            [message["state"] for message in self.messages],
            ["listening", "speaking", "recognizing", "transcript",
             "speaking", "recognizing", "transcript"],
        )

    async def test_discard_late_transcript_after_stop_and_restart(self):
        started, release = asyncio.Event(), asyncio.Event()

        class DelayedModels(Models):
            async def transcribe(self, samples):
                started.set()
                try:
                    await release.wait()
                except asyncio.CancelledError:
                    return "过期结果"
                return "正常结果"

        capture = await self.setup_capture(DelayedModels())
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
        capture = await self.setup_capture(Models())
        capture.interrupt_answer = lambda: 7
        await capture.receive(b"\x01\x00")
        self.assertEqual(self.messages[-1]["stopped_turn"], 7)
        capture.supersede_with_text(8)
        await capture.receive(b"\x00\x00")
        self.assertEqual(self.messages[-1]["state"], "listening")
        self.assertIsNone(capture.task)
        await self.speak(capture)
        await capture.task
        self.assertEqual(self.messages[-1]["manual_turn"], 8)
        self.assertEqual(self.messages[-1]["state"], "transcript")

    async def test_overlong_speech_recovers_after_nonspeech_background(self):
        capture = await self.setup_capture(Models())
        with patch("avatarrt.voice_input.MAX_SAMPLES", 2), patch("avatarrt.voice_input.SAMPLE_RATE", 3):
            for _ in range(4):
                await capture.receive(b"\x01\x00")
            self.assertEqual(self.messages[-1]["state"], "error")
            await capture.receive(b"\x02\x00")
            await capture.receive(b"\x01\x00")
            self.assertEqual(self.messages[-1]["state"], "error")
            for _ in range(2):
                await capture.receive(b"\x02\x00")
            self.assertEqual(self.messages[-1]["state"], "listening")
            await self.speak(capture)
            await capture.task
            self.assertEqual(self.messages[-1]["state"], "transcript")
