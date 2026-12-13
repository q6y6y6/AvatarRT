import asyncio
import unittest
from threading import Event
from unittest.mock import AsyncMock, Mock, patch

import numpy as np

from voice_fixture import Detector, SILENCE, SPEECH
from avatarrt.adapters.contracts import INPUT_FRAME_SAMPLES
from avatarrt.voice_input import MAX_SAMPLES, VoiceInput

BACKGROUND = b"\x02\x00" * INPUT_FRAME_SAMPLES


class RecognitionFixture:
    async def transcribe(self, samples):
        return "识别结果"


class VoiceInputTests(unittest.IsolatedAsyncioTestCase):
    async def setup_capture(self, recognizer, detector_factory=Detector, *, hold=False):
        self.messages = []

        async def send(message):
            self.messages.append(message)

        capture = VoiceInput(recognizer, detector_factory, send)
        await capture.start(1, hold=hold)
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

    async def test_speech_onset_interrupts_and_invalidates_unsubmitted_transcript(self):
        capture = await self.setup_capture(RecognitionFixture())
        await self.speak(capture)
        await capture.task
        previous = capture.revision
        capture.interrupt_answer = lambda: 7
        await capture.receive(SPEECH)
        self.assertEqual(self.messages[-1]["stopped_turn"], 7)
        self.assertIsNone(capture.take_transcript(1, previous))
        await capture.receive(SILENCE)
        await capture.task
        self.assertIsNone(capture.take_transcript(1, previous))
        self.assertEqual(capture.take_transcript(1, capture.revision), "识别结果")

    async def test_restarting_microphone_discards_unfinished_speech(self):
        recognizer = Mock(transcribe=AsyncMock(return_value="新一句"))
        capture = await self.setup_capture(recognizer)
        await capture.receive(SPEECH)
        await capture.start(2)
        await capture.receive(SILENCE)
        self.assertEqual(self.messages[-1]["state"], "listening")
        self.assertIsNone(capture.task)
        await self.speak(capture)
        await capture.task
        recognizer.transcribe.assert_awaited_once()
        self.assertEqual(capture.take_transcript(2, capture.revision), "新一句")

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

    async def test_recovery_respects_the_selected_endpoint_after_overlong_speech(self):
        class PatientDetector(Detector):
            end_silence_samples = 4 * INPUT_FRAME_SAMPLES

        capture = await self.setup_capture(RecognitionFixture(), PatientDetector)
        with patch.multiple("avatarrt.voice_input", MAX_SAMPLES=2 * INPUT_FRAME_SAMPLES,
                            RECOVERY_SILENCE_SAMPLES=2 * INPUT_FRAME_SAMPLES):
            for _ in range(3):
                await capture.receive(SPEECH)
            for _ in range(3):
                await capture.receive(SILENCE)
            self.assertEqual(self.messages[-1]["state"], "error")
            await capture.receive(SILENCE)
            self.assertEqual(self.messages[-1]["state"], "listening")

    async def test_overlong_speech_ends_only_after_confirmed_silence(self):
        class EndpointDetector(Detector):
            recovery_silence_samples = -INPUT_FRAME_SAMPLES

        recognizer = Mock(transcribe=AsyncMock(return_value="新一句"))
        capture = await self.setup_capture(recognizer, EndpointDetector)
        with patch.multiple("avatarrt.voice_input", MAX_SAMPLES=2 * INPUT_FRAME_SAMPLES,
                            RECOVERY_SILENCE_SAMPLES=2 * INPUT_FRAME_SAMPLES):
            for _ in range(3):
                await capture.receive(SPEECH)
            await capture.receive(SILENCE)
            await capture.receive(BACKGROUND)
            await capture.receive(BACKGROUND)
            await capture.receive(SPEECH)
            self.assertEqual(self.messages[-1]["state"], "error")
            capture.detector.recovery_silence_samples = 2 * INPUT_FRAME_SAMPLES
            await capture.receive(SILENCE)
            self.assertEqual(self.messages[-1]["state"], "listening")
            recognizer.transcribe.assert_not_called()
            await self.speak(capture)
            await capture.task
            recognizer.transcribe.assert_awaited_once()
            self.assertEqual(capture.take_transcript(1, capture.revision), "新一句")

    async def test_detector_reset_does_not_release_tail_of_a_long_utterance(self):
        class ResetDetector(Detector):
            def accept(self, samples):
                self.recovery_silence_samples = None
                if samples[0] == 2 / 32768:
                    self.recovery_silence_samples = -INPUT_FRAME_SAMPLES
                    self.speech = None
                    return False, []
                return super().accept(samples)

        recognizer = Mock(transcribe=AsyncMock(return_value="新一句"))
        capture = await self.setup_capture(recognizer, ResetDetector)
        with patch.multiple("avatarrt.voice_input", MAX_SAMPLES=2 * INPUT_FRAME_SAMPLES,
                            RECOVERY_SILENCE_SAMPLES=2 * INPUT_FRAME_SAMPLES):
            for _ in range(3):
                await capture.receive(SPEECH)
            await capture.receive(BACKGROUND)
            await capture.receive(SILENCE)
            await self.speak(capture)
            self.assertEqual(self.messages[-1]["state"], "error")
            await capture.receive(SILENCE)
            self.assertEqual(self.messages[-1]["state"], "listening")
            recognizer.transcribe.assert_not_called()
            await self.speak(capture)
            await capture.task
            self.assertEqual(capture.take_transcript(1, capture.revision), "新一句")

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

    async def test_transcript_references_require_exact_integer_ids_without_consuming_on_error(self):
        capture = await self.setup_capture(RecognitionFixture())
        await self.speak(capture)
        await capture.task
        revision = capture.revision
        for number, ref in ((True, revision), (1, float(revision)), (1.0, revision), (1, revision - 1)):
            with self.subTest(capture=number, revision=ref):
                self.assertIsNone(capture.take_transcript(number, ref))
        self.assertEqual(capture.take_transcript(1, revision), "识别结果")
        self.assertIsNone(capture.take_transcript(1, revision))

    async def test_recognition_error_does_not_log_private_input(self):
        class Recognizer:
            async def transcribe(self, samples):
                raise RuntimeError("private-audio-path")

        capture = await self.setup_capture(Recognizer())
        with self.assertLogs("avatarrt.voice_input", "WARNING") as log:
            await self.speak(capture)
            await capture.task
        self.assertIn("RuntimeError", log.output[0])
        self.assertEqual(self.messages[-1]["state"], "error")
        self.assertNotIn("private-audio-path", str(log.output) + str(self.messages))

    async def test_detector_setup_does_not_block_other_sessions_or_restore_a_stopped_capture(self):
        entered, release = asyncio.Event(), Event()
        loop = asyncio.get_running_loop()
        messages = []

        def load():
            loop.call_soon_threadsafe(entered.set)
            release.wait(1)
            return Detector()

        async def send(message):
            messages.append(message)

        capture = VoiceInput(RecognitionFixture(), load, send)
        start = asyncio.create_task(capture.start(1))
        try:
            await asyncio.wait_for(entered.wait(), 2)
            self.assertFalse(start.done())
            capture.stop()
            other = await self.setup_capture(RecognitionFixture())
            await self.speak(other)
            await other.task
            self.assertEqual(other.take_transcript(1, other.revision), "识别结果")
        finally:
            release.set()
            await start
        self.assertIsNone(capture.detector)
        self.assertIsNone(capture.capture)
        self.assertEqual(messages, [])

    async def test_detector_setup_failure_stops_capture_and_allows_retry(self):
        factory = Mock(side_effect=[ValueError("/private/vad.onnx"), Detector()])
        with self.assertLogs("avatarrt.voice_input", "WARNING") as log:
            capture = await self.setup_capture(RecognitionFixture(), factory)
        error, = self.messages
        self.assertEqual((error["state"], error["capture"], error["stopped"]), ("error", 1, True))
        self.assertIn("重新开启麦克风", error["text"])
        self.assertIn("ValueError", log.output[0])
        self.assertNotIn("/private/", str(log.output) + str(self.messages))
        self.assertIsNone(capture.capture)
        await self.speak(capture)
        self.assertEqual(len(self.messages), 1)
        await capture.start(2)
        await self.speak(capture)
        await capture.task
        self.assertEqual(capture.take_transcript(2, capture.revision), "识别结果")

    async def test_detector_failure_drops_pending_recognition_and_ignores_further_frames(self):
        started = asyncio.Event()

        async def late_transcript(samples):
            started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                return "迟到结果"

        capture = await self.setup_capture(Mock(transcribe=late_transcript))
        await self.speak(capture)
        task = capture.task
        await asyncio.wait_for(started.wait(), 1)
        capture.detector.accept = Mock(side_effect=RuntimeError("private-frame"))
        with self.assertLogs("avatarrt.voice_input", "WARNING") as log:
            await capture.receive(SPEECH)
        await asyncio.wait_for(task, 1)
        await self.speak(capture)
        self.assertIsNone(capture.capture)
        self.assertIsNone(capture.detector)
        self.assertIsNone(capture.task)
        self.assertIsNone(capture.transcript)
        self.assertEqual([event["state"] for event in self.messages],
                         ["listening", "speaking", "recognizing", "error"])
        self.assertTrue(self.messages[-1]["stopped"])
        self.assertNotIn("private-frame", str(log.output) + str(self.messages))

    async def test_detector_timeout_stops_capture_before_worker_finishes(self):
        release = Event()

        def load():
            release.wait(2)
            return Detector()

        try:
            with patch("avatarrt.voice_input.VOICE_TIMEOUT", .02), self.assertLogs("avatarrt.voice_input") as log:
                capture = await asyncio.wait_for(self.setup_capture(RecognitionFixture(), load), 1)
        finally:
            release.set()
        self.assertIn("TimeoutError", log.output[0])
        self.assertTrue(self.messages[-1]["stopped"])
        self.assertIsNone(capture.detector)
        self.assertIsNone(capture.capture)

    async def test_recognition_timeout_and_invalid_result_are_recoverable_on_same_capture(self):
        results = iter([None, b"private-answer", "可以继续"])

        async def recognize(samples):
            result = next(results)
            if result is None:
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    return "迟到结果"
            return result

        capture = await self.setup_capture(Mock(transcribe=recognize))
        for cause in ("TimeoutError", "TypeError"):
            with patch("avatarrt.voice_input.VOICE_TIMEOUT", .02), self.assertLogs("avatarrt.voice_input") as log:
                await self.speak(capture)
                await asyncio.wait_for(capture.task, 1)
            self.assertIn(cause, log.output[0])
            self.assertNotIn("private-answer", str(log.output) + str(self.messages))
            self.assertEqual(self.messages[-1]["state"], "error")
            self.assertFalse(self.messages[-1].get("stopped"))
            self.assertIsNone(capture.take_transcript(1, capture.revision))
        await self.speak(capture)
        await capture.task
        self.assertEqual(capture.take_transcript(1, capture.revision), "可以继续")

    async def test_hold_submits_every_sample_including_pauses_once_and_without_early_decode(self):
        detector = Detector()
        detector.early_samples = np.ones(INPUT_FRAME_SAMPLES, dtype=np.float32)
        recognizer = Mock(supports_early_asr=True, transcribe=AsyncMock(return_value="完整提问"))
        capture = await self.setup_capture(recognizer, lambda: detector, hold=True)
        capture.interrupt_answer = Mock(return_value=7)
        frames = [BACKGROUND, SPEECH, *([SILENCE] * 40), SPEECH]
        for frame in frames:
            await capture.receive(frame)
        await asyncio.sleep(0)
        recognizer.transcribe.assert_not_called()
        capture.interrupt_answer.assert_called_once_with()
        self.assertEqual(self.messages[-1]["stopped_turn"], 7)

        await capture.commit()
        await capture.commit()
        await capture.receive(SPEECH)
        await capture.task
        await capture.commit()
        self.assertEqual([m["state"] for m in self.messages],
                         ["listening", "speaking", "recognizing", "transcript"])
        recognizer.transcribe.assert_awaited_once()
        expected = np.frombuffer(b"".join(frames), dtype="<i2").astype(np.float32) / 32768
        np.testing.assert_array_equal(recognizer.transcribe.call_args.args[0], expected)
        self.assertEqual(capture.take_transcript(1, capture.revision), "完整提问")
        self.assertIsNone(capture.take_transcript(1, capture.revision))

    async def test_hold_limits_total_audio_even_before_speech_onset(self):
        recognizer = Mock(transcribe=AsyncMock(return_value="一句话"))
        capture = await self.setup_capture(recognizer, hold=True)
        capture.interrupt_answer = Mock()
        limit = MAX_SAMPLES // INPUT_FRAME_SAMPLES
        for _ in range(limit):
            await capture.receive(SILENCE)
        self.assertEqual(self.messages[-1]["state"], "listening")
        await capture.receive(SPEECH)
        await capture.commit()
        error = self.messages[-1]
        self.assertEqual((error["state"], error["capture"], error["stopped"]), ("error", 1, True))
        self.assertIn("25 秒", error["text"])
        self.assertIsNone(capture.capture)
        self.assertIsNone(capture.detector)
        capture.interrupt_answer.assert_not_called()
        recognizer.transcribe.assert_not_called()

        await capture.start(2, hold=True)
        await capture.receive(SPEECH)
        for _ in range(limit - 1):
            await capture.receive(SILENCE)
        await capture.commit()
        await capture.task
        self.assertEqual(len(recognizer.transcribe.call_args.args[0]), limit * INPUT_FRAME_SAMPLES)
        self.assertEqual(capture.take_transcript(2, capture.revision), "一句话")

    async def test_hold_failure_stops_capture_and_rejects_late_asr_after_timeout(self):
        async def late_result(samples):
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                return "迟到结果"

        recognizer = Mock(transcribe=late_result)
        capture = await self.setup_capture(recognizer, hold=True)
        await capture.receive(SPEECH)
        with patch("avatarrt.voice_input.VOICE_TIMEOUT", .02), self.assertLogs("avatarrt.voice_input"):
            await capture.commit()
            await asyncio.wait_for(capture.task, 1)
        self.assertTrue(self.messages[-1]["stopped"])
        self.assertIsNone(capture.capture)
        self.assertIsNone(capture.transcript)

        for index, result in enumerate(["", "a" * 301], start=2):
            recognizer.transcribe = AsyncMock(return_value=result)
            await capture.start(index, hold=True)
            await capture.receive(SPEECH)
            await capture.commit()
            await capture.task
            error = self.messages[-1]
            self.assertEqual((error["state"], error["capture"], error["stopped"]), ("error", index, True))
            self.assertIsNone(capture.capture)

        recognizer.transcribe = AsyncMock(return_value="正常")
        await capture.start(4, hold=True)
        await capture.receive(SPEECH)
        await capture.commit()
        await capture.task
        self.assertEqual(capture.take_transcript(4, capture.revision), "正常")

    async def test_hold_detector_failure_or_cancel_discards_the_entire_recording(self):
        recognizer = Mock(transcribe=AsyncMock(return_value="不可提交"))
        capture = await self.setup_capture(recognizer, hold=True)
        capture.detector.accept = Mock(side_effect=RuntimeError("private-detector"))
        with self.assertLogs("avatarrt.voice_input") as log:
            await capture.receive(SPEECH)
        await capture.commit()
        self.assertTrue(self.messages[-1]["stopped"])
        self.assertNotIn("private-detector", str(log.output) + str(self.messages))
        await capture.start(2, hold=True)
        await capture.receive(SPEECH)
        capture.stop()
        await capture.commit()
        await capture.receive(SPEECH)
        recognizer.transcribe.assert_not_called()
        self.assertEqual([m["state"] for m in self.messages], ["listening", "error", "listening", "speaking"])

    async def test_hold_restart_during_recognizing_notification_cannot_claim_previous_audio(self):
        blocked, release = asyncio.Event(), asyncio.Event()
        recognizer = Mock(transcribe=AsyncMock(return_value="旧录音"))
        capture = await self.setup_capture(recognizer, hold=True)

        async def send(event):
            if event["state"] == "recognizing":
                blocked.set()
                await release.wait()

        capture.send = send
        await capture.receive(SPEECH)
        commit = asyncio.create_task(capture.commit())
        try:
            await asyncio.wait_for(blocked.wait(), 1)
            await capture.start(2, hold=True)
        finally:
            release.set()
            await commit
        self.assertIsNone(capture.task)
        recognizer.transcribe.assert_not_called()
