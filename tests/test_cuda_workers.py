import asyncio
import wave
from importlib.util import find_spec
from io import BytesIO
from threading import Event
from unittest import IsolatedAsyncioTestCase, TestCase, skipUnless
from unittest.mock import Mock, patch

import numpy as np
from aiohttp.test_utils import TestClient, TestServer

from avatarrt.adapters.dialogue.http_dialogue import HTTPDialogue
from avatarrt.adapters.dialogue.qwen_worker import create_app as chat_app
from avatarrt.adapters.tts.qwen.worker import QwenSpeech, create_app as speech_app


class WorkerTests(IsolatedAsyncioTestCase):
    async def client(self, app):
        client = TestClient(TestServer(app, handler_cancellation=True))
        await client.start_server()
        self.addAsyncCleanup(client.close)
        return client

    async def test_serves_chat_sse_to_framework(self):
        def generate(messages, limit, temperature, emit, cancelled):
            self.assertEqual(messages[-1], {"role": "user", "content": "三加五？"})
            self.assertEqual(limit, 160)
            emit("等于")
            emit("八。")

        model = Mock(generate=generate)
        client = await self.client(chat_app(model, "qwen"))
        dialogue = HTTPDialogue(client.session, str(client.make_url("/v1/chat/completions")), "qwen")
        self.assertEqual([p async for p in dialogue.reply("三加五？", [])], ["等于八。"])
        async with client.post("/v1/chat/completions", data=b"{") as resp:
            self.assertEqual(resp.status, 400)

    async def test_disconnect_signals_generation(self):
        stopped = Event()

        def generate(messages, limit, temperature, emit, cancelled):
            emit("开始")
            if cancelled.wait(3):
                stopped.set()

        client = await self.client(chat_app(Mock(generate=generate), "qwen"))
        response = await client.post("/v1/chat/completions", json={
            "model": "qwen", "stream": True, "messages": [{"role": "user", "content": "继续"}]})
        await response.content.readline()
        response.close()
        self.assertTrue(await asyncio.to_thread(stopped.wait, 2))

    async def test_speech_preserves_native_rate_and_voice(self):
        speaker = QwenSpeech.__new__(QwenSpeech)
        def generate(**kwargs):
            self.assertEqual(kwargs["speaker"], "Serena")
            yield np.array([0.5, -0.25]), 24000, None
        speaker.engine = Mock(generate_custom_voice_streaming=generate)
        client = await self.client(speech_app(speaker, "qwen", "Serena"))
        payload = {"input": "你好", "model": "qwen", "voice": "Serena"}
        async with client.post("/v1/audio/speech", json=payload) as resp:
            self.assertEqual(resp.status, 200)
            with wave.open(BytesIO(await resp.read())) as wav:
                self.assertEqual(wav.getparams()[:4], (1, 2, 24000, 2))
        async with client.post("/v1/audio/speech", json=payload | {"voice": "other"}) as resp:
            self.assertEqual(resp.status, 400)


class SpeechGenerationTests(TestCase):
    def test_cancel_before_first_chunk_closes_generator(self):
        closed = Event()
        def stream(**kwargs):
            try:
                yield np.ones(1), 24000, None
            finally:
                closed.set()
        speaker = QwenSpeech.__new__(QwenSpeech)
        speaker.engine = Mock(generate_custom_voice_streaming=stream)
        cancelled = Event()
        cancelled.set()
        self.assertEqual(speaker.synthesize("你好", "Serena", cancelled), b"")
        self.assertTrue(closed.is_set())

    def test_first_chunk_error_remains_diagnostic(self):
        stream = Mock()
        stream.__iter__ = Mock(side_effect=RuntimeError("first chunk failed"))
        speaker = QwenSpeech.__new__(QwenSpeech)
        speaker.engine = Mock()
        speaker.engine.generate_custom_voice_streaming.return_value = stream
        with self.assertRaisesRegex(RuntimeError, "first chunk failed"):
            speaker.synthesize("你好", "Serena", Event())


@skipUnless(find_spec("torch") and find_spec("cv2"), "requires the renderer environment")
class DeviceTests(TestCase):
    def test_explicit_cuda_never_falls_back(self):
        from avatarrt.adapters.avatar.wav2lip.worker import render_device
        with patch("torch.cuda.is_available", return_value=True):
            self.assertEqual(render_device("cuda", False), "cuda")
        with patch("torch.cuda.is_available", return_value=False), self.assertRaisesRegex(RuntimeError, "CUDA"):
            render_device("cuda", True)

    def test_default_keeps_mac_policy(self):
        from avatarrt.adapters.avatar.wav2lip.worker import render_device
        with patch("torch.backends.mps.is_available", return_value=True):
            self.assertEqual(render_device("default", False), "mps")
        with patch("torch.backends.mps.is_available", return_value=False):
            self.assertEqual(render_device("default", True), "cpu")
            with self.assertRaises(RuntimeError):
                render_device("default", False)
