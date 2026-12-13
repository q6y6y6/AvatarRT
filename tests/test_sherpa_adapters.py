import asyncio
import unittest
import wave
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from aiohttp.test_utils import TestClient, TestServer

from avatarrt.__main__ import RECOGNIZERS
from avatarrt.adapters.asr.sherpa import SherpaRecognizer
from avatarrt.adapters.tts.vits.worker import MODEL, create_app
from avatarrt.adapters.vad.sherpa import SherpaVAD


class RecognizerTests(unittest.IsolatedAsyncioTestCase):
    async def test_selected_recognizer_decodes_one_utterance(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            model, tokens = root / "model.int8.onnx", root / "tokens.txt"
            model.touch()
            tokens.touch()
            for name, method, key in [("sensevoice", "from_sense_voice", "model"),
                                      ("paraformer", "from_paraformer", "paraformer")]:
                with self.subTest(name=name), patch(f"sherpa_onnx.OfflineRecognizer.{method}") as load:
                    engine = load.return_value
                    stream = engine.create_stream.return_value
                    stream.result.text = " 八 "
                    recognizer = RECOGNIZERS[name](root)
                    try:
                        samples = np.zeros(512, dtype=np.float32)
                        self.assertEqual(await recognizer.transcribe(samples), "八")
                        self.assertEqual(load.call_args.kwargs[key], str(model))
                        self.assertEqual(load.call_args.kwargs["tokens"], str(tokens))
                        stream.accept_waveform.assert_called_once_with(16000, samples)
                        engine.decode_stream.assert_called_once_with(stream)
                    finally:
                        recognizer.close()

    def queued_recognizer(self, *, fail_first=False):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        for name in ("model.int8.onnx", "tokens.txt"):
            (root / name).touch()
        recognizer = SherpaRecognizer(root, Mock())
        self.addCleanup(recognizer.close)
        started, resume = Event(), Event()
        self.addCleanup(resume.set)

        def decode(samples):
            if samples[0] == 1:
                started.set()
                if not resume.wait(3):
                    raise TimeoutError
                if fail_first:
                    raise RuntimeError("已取消的识别失败")
            return str(int(samples[0]))

        recognizer._decode = Mock(side_effect=decode)
        return recognizer, started, resume

    async def test_cancelled_requests_leave_no_audio_behind_a_running_decode(self):
        recognizer, started, resume = self.queued_recognizer(fail_first=True)
        with patch.object(recognizer._executor, "submit", wraps=recognizer._executor.submit) as submit:
            first = asyncio.create_task(recognizer.transcribe(np.ones(512)))
            self.assertTrue(await asyncio.to_thread(started.wait, 1))
            first.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await first
            for i in range(2, 12):
                request = asyncio.create_task(recognizer.transcribe(np.full(512, i)))
                await asyncio.sleep(0)
                request.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await request
            last = asyncio.create_task(recognizer.transcribe(np.full(512, 12)))
            await asyncio.sleep(0)
            self.assertEqual(submit.call_count, 1)
            resume.set()
            self.assertEqual(await asyncio.wait_for(last, 1), "12")
            self.assertEqual(submit.call_count, 2)

    async def test_cancelling_a_waiter_keeps_the_running_result_and_order_across_loops(self):
        recognizer, started, resume = self.queued_recognizer()
        first = asyncio.create_task(asyncio.to_thread(asyncio.run, recognizer.transcribe(np.ones(512))))
        self.assertTrue(await asyncio.to_thread(started.wait, 1))
        pending = [asyncio.create_task(recognizer.transcribe(np.full(512, i))) for i in (2, 3, 4)]
        await asyncio.sleep(0)
        pending[1].cancel()
        with self.assertRaises(asyncio.CancelledError):
            await pending[1]
        resume.set()
        async with asyncio.timeout(2):
            self.assertEqual(await asyncio.gather(first, pending[0], pending[2]), ["1", "2", "4"])
        self.assertEqual([call.args[0][0] for call in recognizer._decode.call_args_list], [1, 2, 4])

    async def test_shutdown_cancels_waiters_without_waiting_for_native_decode(self):
        recognizer, started, resume = self.queued_recognizer()
        first = asyncio.create_task(recognizer.transcribe(np.ones(512)))
        self.assertTrue(await asyncio.to_thread(started.wait, 1))
        waiting = asyncio.create_task(recognizer.transcribe(np.zeros(512)))
        await asyncio.sleep(0)
        recognizer.close()
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(waiting, 1)
        with self.assertRaises(RuntimeError):
            await recognizer.transcribe(np.zeros(512))
        resume.set()
        self.assertEqual(await asyncio.wait_for(first, 1), "1")


class WindowTests(unittest.TestCase):
    def test_detector_receives_its_native_window_in_order(self):
        frame = np.linspace(-1, 1, 512, dtype=np.float32)
        for name, size in [("silero", 512), ("ten", 256)]:
            with self.subTest(name=name), patch("sherpa_onnx.VoiceActivityDetector") as factory:
                vad = SherpaVAD(Path("vad.onnx"), name)
                detector = factory.return_value
                detector.is_speech_detected.return_value = True
                detector.empty.side_effect = [False, True]
                detector.front.samples = [0.25]
                detector.front.start = 0
                speaking, segments = vad.accept(frame)
                config = factory.call_args.args[0]
                settings = getattr(config, f"{name}_vad")
                self.assertEqual((settings.model, settings.window_size), ("vad.onnx", size))
                chunks = [call.args[0] for call in detector.accept_waveform.call_args_list]
                self.assertTrue(all(len(chunk) == size for chunk in chunks))
                np.testing.assert_array_equal(np.concatenate(chunks), frame)
                self.assertTrue(speaking)
                np.testing.assert_array_equal(segments, [[0.25]])
                detector.pop.assert_called_once()

    def test_shortened_native_endpoint_does_not_confirm_full_silence(self):
        with patch("sherpa_onnx.VoiceActivityDetector") as factory:
            vad = SherpaVAD(Path("vad.onnx"))
            detector = factory.return_value
            detector.is_speech_detected.return_value = False
            detector.empty.return_value = True
            frame = np.zeros(512, dtype=np.float32)
            for i, (quiet, credit) in enumerate(((1600, -1600), (8800, 8800)), 1):
                for _ in range(19):
                    vad.accept(frame)
                detector.front.start = (i - 1) * 20 * 512
                detector.front.samples = [0.25] * (20 * 512 - quiet)
                detector.empty.side_effect = [False, True]
                vad.accept(frame)
                self.assertEqual(vad.recovery_silence_samples, credit)
                detector.empty.side_effect = None
            vad.accept(frame)
            self.assertIsNone(vad.recovery_silence_samples)

    def test_continuous_speech_resets_native_buffers_but_completed_segments_do_not(self):
        primary, shadow = Mock(), Mock()
        primary.is_speech_detected.return_value = True
        primary.empty.side_effect = [True, True, False, True, True, True, True, True]
        primary.front.start = 0
        primary.front.samples = [0.25]
        shadow.empty.return_value = True
        frame = np.zeros(512, dtype=np.float32)
        with patch("sherpa_onnx.VoiceActivityDetector", side_effect=[primary, shadow]), \
                patch("avatarrt.adapters.vad.sherpa.MAX_ACTIVE_SAMPLES", 3 * len(frame)):
            vad = SherpaVAD("vad.onnx", early_asr=True)
            for i in range(5):
                vad.accept(frame + i)
            primary.reset.assert_not_called()
            self.assertEqual(vad.accept(frame + 5), (True, []))
            for detector in (primary, shadow):
                detector.reset.assert_called_once_with()
                replay = [call.args[0] for call in detector.accept_waveform.call_args_list[-3:]]
                np.testing.assert_array_equal(replay, [frame + 3, frame + 4, frame + 5])
            self.assertEqual(vad.recovery_silence_samples, -3200)
            self.assertIsNone(vad.early_samples)


class VitsTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.model = Mock(num_speakers=174)
        self.client = TestClient(TestServer(create_app(self.model), handler_cancellation=True))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)
        self.request = dict(model=MODEL, input="测试", voice="66")

    async def test_health_exposes_loaded_vits_without_synthesis(self):
        async with self.client.get("/health") as response:
            self.assertEqual(response.status, 200)
            self.assertEqual(await response.json(), {"ready": True, "model": MODEL, "device": "cpu"})
        self.model.generate.assert_not_called()

    async def test_speaker_and_native_wav(self):
        self.model.generate.return_value = SimpleNamespace(samples=[-1, 0, 1], sample_rate=8000)
        async with self.client.post("/v1/audio/speech", json=self.request) as response:
            self.assertEqual((response.status, response.content_type), (200, "audio/wav"))
            with wave.open(BytesIO(await response.read())) as wav:
                self.assertEqual(wav.getparams()[:4], (1, 2, 8000, 3))
                self.assertEqual(np.frombuffer(wav.readframes(3), "<i2").tolist(), [-32767, 0, 32767])
        self.assertEqual(self.model.generate.call_args.kwargs["sid"], 66)

    async def test_reject_unknown_model_and_speaker(self):
        for overrides in ({"model": "other"}, {"voice": "174"}, {"voice": "-1"}):
            async with self.client.post("/v1/audio/speech", json=self.request | overrides) as response:
                self.assertEqual(response.status, 400)
        self.model.generate.assert_not_called()

    async def test_disconnect_stops_generation_at_callback(self):
        started, stopped = Event(), Event()

        def generate(text, sid, callback):
            started.set()
            for _ in range(150):
                if not callback([], 0.5):
                    stopped.set()
                    break
                stopped.wait(0.02)
            return SimpleNamespace(samples=[0], sample_rate=8000)

        self.model.generate.side_effect = generate
        task = asyncio.create_task(self.client.post("/v1/audio/speech", json=self.request))
        self.assertTrue(await asyncio.to_thread(started.wait, 2))
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(await asyncio.to_thread(stopped.wait, 2))
