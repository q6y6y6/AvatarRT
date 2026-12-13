"""Speculative SenseVoice decoding must preserve the official Silero endpoint."""
import asyncio
import unittest
from unittest.mock import AsyncMock, Mock, patch

import numpy as np

from avatarrt.__main__ import main
from avatarrt.adapters.contracts import INPUT_FRAME_SAMPLES
from avatarrt.adapters.vad.sherpa import SherpaVAD
from avatarrt.voice_input import VoiceInput
from voice_fixture import Detector, SILENCE, SPEECH


class PreviewDetector(Detector):
    def accept(self, samples):
        active, segments = super().accept(samples)
        self.early_samples = samples.copy() if active else None
        return active, segments


class EarlyRecognitionTests(unittest.IsolatedAsyncioTestCase):
    async def capture(self, transcribe, *, supported=True):
        self.events = []

        async def send(event):
            self.events.append(event)

        model = Mock(transcribe=transcribe, supports_early_asr=supported)
        voice = VoiceInput(model, PreviewDetector, send)
        await voice.start(1)
        self.addCleanup(voice.stop)
        return voice

    async def test_only_one_preview_and_no_transcript_before_confirmation(self):
        transcribe = AsyncMock(return_value="完整提问")
        voice = await self.capture(transcribe)
        voice.interrupt_answer = Mock(return_value=3)
        await voice.receive(SPEECH)
        await voice.preview[1]
        await voice.receive(SPEECH)
        self.assertEqual([event["state"] for event in self.events], ["listening", "speaking"])
        self.assertEqual(self.events[-1]["stopped_turn"], 3)
        self.assertIsNone(voice.take_transcript(1, voice.revision))
        await voice.receive(SILENCE)
        await voice.task
        transcribe.assert_awaited_once()
        voice.interrupt_answer.assert_called_once_with()
        self.assertEqual(voice.take_transcript(1, voice.revision), "完整提问")
        self.assertIsNone(voice.preview)

    async def test_equal_length_but_one_sample_changed_requires_fresh_decode(self):
        transcribe = AsyncMock(side_effect=["不完整", "完整提问"])
        voice = await self.capture(transcribe)
        await voice.receive(SPEECH)
        await voice.preview[1]
        voice.detector.speech[-1] = 0
        await voice.receive(SILENCE)
        await voice.task
        self.assertEqual(transcribe.await_count, 2)
        self.assertEqual(voice.take_transcript(1, voice.revision), "完整提问")
        self.assertNotIn("不完整", str(self.events))

    async def test_failed_or_cancelled_preview_retries_after_confirmation(self):
        for failure in (RuntimeError("private-model"), asyncio.CancelledError(), "  ", b"invalid"):
            with self.subTest(failure=type(failure)):
                transcribe = AsyncMock(side_effect=[failure, "确认后重试"])
                voice = await self.capture(transcribe)
                await voice.receive(SPEECH)
                await voice.receive(SILENCE)
                await voice.task
                self.assertEqual(transcribe.await_count, 2)
                self.assertEqual(voice.take_transcript(1, voice.revision), "确认后重试")
                self.assertNotIn("private-model", str(self.events))

    async def test_recognizer_must_support_preview(self):
        transcribe = AsyncMock(return_value="确认后才识别")
        voice = await self.capture(transcribe, supported=False)
        await voice.receive(SPEECH)
        self.assertIsNone(voice.preview)
        await voice.receive(SILENCE)
        await voice.task
        transcribe.assert_awaited_once()

    async def test_pending_decode_is_cancelled_on_another_utterance(self):
        started = asyncio.Event()

        async def decode(samples):
            if started.is_set():
                return "下一句"
            started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                return "已取消"

        voice = await self.capture(decode)
        await voice.receive(SPEECH)
        await asyncio.wait_for(started.wait(), 1)
        await voice.receive(SILENCE)
        old = voice.task
        await asyncio.sleep(0)
        await voice.receive(SPEECH)
        await asyncio.gather(old, return_exceptions=True)
        await voice.receive(SILENCE)
        await voice.task
        self.assertEqual(voice.take_transcript(1, voice.revision), "下一句")
        self.assertNotIn("已取消", str(self.events))

    async def test_expired_preview_cannot_publish_late_result(self):
        async def decode(samples):
            if not started.is_set():
                started.set()
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    return "过期"
            return "重试"

        started = asyncio.Event()
        voice = await self.capture(decode)
        with patch("avatarrt.voice_input.VOICE_TIMEOUT", .02):
            await voice.receive(SPEECH)
            await asyncio.wait_for(voice.preview[1], 1)
        await voice.receive(SILENCE)
        await voice.task
        self.assertEqual(voice.take_transcript(1, voice.revision), "重试")

    async def test_stop_and_long_speech_release_unconfirmed_work(self):
        for stop in (True, False):
            with self.subTest(stop=stop), patch("avatarrt.voice_input.MAX_SAMPLES", INPUT_FRAME_SAMPLES):
                async def decode(samples):
                    await asyncio.Future()

                voice = await self.capture(decode)
                await voice.receive(SPEECH)
                task = voice.preview[1]
                if stop:
                    voice.stop()
                else:
                    await voice.receive(SPEECH)
                    self.assertEqual(self.events[-1]["state"], "error")
                await asyncio.gather(task, return_exceptions=True)
                self.assertTrue(task.cancelled())
                self.assertIsNone(voice.preview)
                self.assertIsNone(voice.take_transcript(1, voice.revision))


class EarlyConfigurationTests(unittest.TestCase):
    args = ["--tts-model", "m", "--tts-voice", "v", "--tts-url", "http://local/s",
            "--avatar-url", "http://local", "--asr-model-dir", ".", "--vad-model", "vad.onnx"]

    def test_incompatible_flags_are_rejected_before_model_load(self):
        for option in (["--asr", "paraformer"], ["--vad", "ten"], ["--max-sessions", "2"]):
            with self.subTest(option=option), patch("avatarrt.__main__.validate_vad_model") as check, \
                    patch("sys.stderr") as error, self.assertRaises(SystemExit) as exit_code:
                main([*self.args, "--early-asr", *option])
            self.assertEqual(exit_code.exception.code, 2)
            check.assert_not_called()
            self.assertIn("--early-asr 需要", str(error.write.call_args))

    def test_only_opt_in_loads_a_second_detector_with_the_same_onset(self):
        for options in ([], ["--early-asr"]):
            with self.subTest(options=options), patch("avatarrt.__main__.validate_vad_model"), \
                    patch.dict("avatarrt.__main__.RECOGNIZERS", sensevoice=Mock()), \
                    patch("avatarrt.__main__.create_app") as app, patch("avatarrt.__main__.web.run_app"), \
                    patch("sherpa_onnx.VoiceActivityDetector") as factory:
                main([*self.args, "--vad-onset-ms", "150", *options])
                app.call_args.args[1]()
                configs = [call.args[0].silero_vad for call in factory.call_args_list]
                self.assertEqual([round(c.min_silence_duration, 3) for c in configs],
                                 [0.55, 0.358] if options else [0.55])
                self.assertTrue(all(round(c.min_speech_duration, 3) == 0.15 for c in configs))

    def test_user_selected_pause_keeps_preview_six_whole_windows_ahead(self):
        with patch("avatarrt.__main__.validate_vad_model"), \
                patch.dict("avatarrt.__main__.RECOGNIZERS", sensevoice=Mock()), \
                patch("avatarrt.__main__.create_app") as app, patch("avatarrt.__main__.web.run_app"), \
                patch("sherpa_onnx.VoiceActivityDetector") as factory:
            main([*self.args, "--early-asr"])
            choices = app.call_args.kwargs["pause_detectors"]
            self.assertEqual(sorted(choices), [390, 550, 870])
            for ms, make_detector in choices.items():
                factory.reset_mock()
                self.assertEqual(make_detector().end_silence_samples, ms * 16)
                settings = [call.args[0].silero_vad for call in factory.call_args_list]
                self.assertEqual([round(c.min_silence_duration * 1000) for c in settings], [ms, ms - 192])

    def test_shadow_error_never_disables_primary_detector(self):
        primary, shadow = Mock(), Mock()
        primary.is_speech_detected.return_value = True
        primary.empty.return_value = True
        shadow.accept_waveform.side_effect = ValueError("private-vad")
        with patch("sherpa_onnx.VoiceActivityDetector", side_effect=[primary, shadow]):
            detector = SherpaVAD("vad.onnx", early_asr=True)
        frame = np.zeros(INPUT_FRAME_SAMPLES, dtype=np.float32)
        with self.assertLogs("avatarrt.adapters.vad.sherpa", "WARNING") as log:
            self.assertEqual(detector.accept(frame), (True, []))
        self.assertEqual(detector.accept(frame), (True, []))
        shadow.accept_waveform.assert_called_once()
        self.assertNotIn("private-vad", str(log.output))
