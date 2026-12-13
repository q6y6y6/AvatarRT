"""Check the real speech limits with deterministic native VAD boundaries."""
import unittest
from unittest.mock import AsyncMock, Mock, patch

import numpy as np

from avatarrt.adapters.contracts import INPUT_FRAME_SAMPLES
from avatarrt.adapters.vad.sherpa import MAX_ACTIVE_SAMPLES, PAUSE_OPTIONS_MS, SherpaVAD
from avatarrt.voice_input import MAX_SAMPLES, VoiceInput
from voice_fixture import SILENCE, SPEECH


class VoiceDurationTests(unittest.IsolatedAsyncioTestCase):
    async def start(self, pause_ms=550):
        self.native = Mock(accept_waveform=lambda _: None)
        self.native.is_speech_detected.return_value = True
        self.native.empty.return_value = True
        with patch("sherpa_onnx.VoiceActivityDetector", return_value=self.native):
            detector = SherpaVAD("vad.onnx", pause_ms=pause_ms)
        self.pending_frames = (MAX_SAMPLES + detector.end_silence_samples) // INPUT_FRAME_SAMPLES
        self.recognizer = Mock(transcribe=AsyncMock(return_value="回答"))
        self.send = AsyncMock()
        self.voice = VoiceInput(self.recognizer, lambda: detector, self.send)
        await self.voice.start(1)
        self.addCleanup(self.voice.stop)

    async def deliver_after_pause(self, samples):
        audio = (SPEECH * self.pending_frames)[:2 * samples]
        audio = audio.ljust(self.pending_frames * len(SPEECH), b"\0")
        for i in range(0, len(audio), len(SPEECH)):
            await self.voice.receive(audio[i:i + len(SPEECH)])
        self.assertEqual(self.send.call_args.args[0]["state"], "speaking")
        await self.finish(samples)

    async def finish(self, samples):
        self.native.is_speech_detected.return_value = False
        self.native.front.start = 0
        self.native.front.samples = np.zeros(samples, dtype=np.float32)
        self.native.empty.side_effect = [False, True]
        await self.voice.receive(SILENCE)
        self.native.empty.side_effect = None

    async def test_exactly_25_seconds_of_speech_allows_every_endpoint_delay(self):
        for pause in PAUSE_OPTIONS_MS:
            with self.subTest(pause=pause):
                await self.start(pause)
                await self.deliver_after_pause(MAX_SAMPLES)
                await self.voice.task
                self.assertEqual(len(self.recognizer.transcribe.call_args.args[0]), MAX_SAMPLES)
                self.assertEqual(self.send.call_args.args[0]["state"], "transcript")

    async def test_one_extra_sample_is_rejected_even_before_the_watchdog(self):
        await self.start()
        await self.deliver_after_pause(MAX_SAMPLES + 1)
        self.assertEqual(self.send.call_args.args[0]["state"], "error")
        self.recognizer.transcribe.assert_not_called()

    async def test_continuous_speech_is_discarded_across_a_native_buffer_reset(self):
        await self.start()
        for _ in range(self.pending_frames):
            await self.voice.receive(SPEECH)
        self.assertEqual(self.send.call_args.args[0]["state"], "speaking")
        await self.voice.receive(SPEECH)
        self.assertEqual(self.send.call_args.args[0]["state"], "error")
        for _ in range((self.pending_frames + 1) * INPUT_FRAME_SAMPLES, MAX_ACTIVE_SAMPLES, INPUT_FRAME_SAMPLES):
            await self.voice.receive(SPEECH)
        self.native.reset.assert_called_once()
        await self.finish(INPUT_FRAME_SAMPLES)
        self.recognizer.transcribe.assert_not_called()
        self.assertEqual(self.send.call_args.args[0]["state"], "listening")
        self.native.is_speech_detected.return_value = True
        await self.voice.receive(SPEECH)
        await self.finish(INPUT_FRAME_SAMPLES)
        await self.voice.task
        self.recognizer.transcribe.assert_awaited_once()
        self.assertEqual(self.voice.take_transcript(1, self.voice.revision), "回答")
