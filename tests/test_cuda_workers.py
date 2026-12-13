import asyncio
import wave
from importlib.util import find_spec
from io import BytesIO
from threading import Event, get_ident
from unittest import IsolatedAsyncioTestCase, TestCase, skipUnless
from unittest.mock import Mock, patch

import numpy as np
from aiohttp import ClientPayloadError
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

    async def test_health_exposes_loaded_models_without_inference(self):
        dialogue, speech = Mock(), Mock()
        dialogue.model.device = "cuda:0"
        models = (
            (chat_app(dialogue, "qwen"), {"model": "qwen", "device": "cuda:0"}),
            (speech_app(speech, "tts", "Serena"), {"model": "tts", "voice": "Serena", "device": "cuda"}),
        )
        for app, details in models:
            client = await self.client(app)
            async with client.get("/health") as response:
                self.assertEqual(response.status, 200)
                self.assertEqual(await response.json(), {"ready": True, **details})
        dialogue.generate.assert_not_called()
        speech.chunks.assert_not_called()
        speech.synthesize.assert_not_called()

    async def test_warmup_uses_serving_threads_before_startup_completes(self):
        dialogue, speech = Mock(), Mock()
        chat_threads, voice_threads = [], []

        def generate(*args):
            chat_threads.append(get_ident())

        def synthesize(*args):
            voice_threads.append(get_ident())
            return b"wav"

        dialogue.warmup.side_effect = dialogue.generate.side_effect = generate
        speech.synthesize.side_effect = synthesize
        chat = await self.client(chat_app(dialogue, "qwen", warmup=True))
        tts = await self.client(speech_app(speech, "tts", "Serena", warmup=True))
        self.assertEqual([len(chat_threads), len(voice_threads)], [1, 1])
        async with chat.post("/v1/chat/completions", json={
            "model": "qwen", "stream": True, "messages": [{"role": "user", "content": "继续"}],
        }) as response:
            self.assertEqual(response.status, 200)
            await response.read()
        async with tts.post("/v1/audio/speech", json={"input": "问好", "model": "tts", "voice": "Serena"}) as response:
            self.assertEqual(response.status, 200)
        for threads in (chat_threads, voice_threads):
            self.assertEqual(threads, [threads[0], threads[0]])
            self.assertNotEqual(threads[0], get_ident())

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

    async def test_token_limit_reaches_the_dialogue_adapter_before_done(self):
        def generate(messages, limit, temperature, emit, cancelled):
            emit("未说完的")
            return "length"

        client = await self.client(chat_app(Mock(generate=generate), "qwen"))
        dialogue = HTTPDialogue(client.session, str(client.make_url("/v1/chat/completions")), "qwen")
        with self.assertRaisesRegex(RuntimeError, "过长"):
            await anext(dialogue.reply("提问", ()))

    async def test_integer_temperature_reaches_both_decoders_as_float(self):
        model = Mock()
        client = await self.client(chat_app(model, "qwen"))
        for value in (1, 2, 0, True, "1", 2.1):
            body = {"model": "qwen", "stream": True, "temperature": value,
                    "messages": [{"role": "user", "content": "继续"}]}
            async with client.post("/v1/chat/completions", json=body) as response:
                await response.read()
                if type(value) is int and value > 0:
                    self.assertEqual(response.status, 200)
                    temperature = model.generate.call_args.args[2]
                    self.assertIsInstance(temperature, float)
                    self.assertEqual(temperature, value)
                else:
                    self.assertEqual(response.status, 400)
        self.assertEqual(model.generate.call_count, 2)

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

    async def test_speech_uses_the_requested_preset_for_both_formats(self):
        engine = Mock()
        engine.synthesize.return_value = b"wav"
        engine.chunks.side_effect = lambda *_: (chunk for chunk in [(b"\x12\x34", 24000)])
        client = await self.client(speech_app(engine, "test", "Serena", speakers=["Ryan"]))
        payload = {"input": "你好", "model": "test", "voice": "Ryan"}
        async with client.post("/v1/audio/speech", json=payload) as response:
            self.assertEqual(await response.read(), b"wav")
        pcm = dict(payload, response_format="pcm", stream=True)
        async with client.post("/v1/audio/speech", json=pcm) as response:
            self.assertEqual(await response.read(), b"\x12\x34")
        self.assertEqual(engine.synthesize.call_args.args[:2], ("你好", "Ryan"))
        self.assertEqual(engine.chunks.call_args.args[:2], ("你好", "Ryan"))
        for voice in ("Unknown", None, ["Serena"]):
            async with client.post("/v1/audio/speech", json=dict(payload, voice=voice)) as response:
                self.assertEqual(response.status, 400)
        self.assertEqual(engine.synthesize.call_count, 1)

    async def test_runaway_speech_aborts_incomplete_pcm_and_releases_the_next_request(self):
        limits = []
        closed = []

        def generate(**kwargs):
            limits.append(kwargs["max_new_tokens"])
            try:
                # Simulate a 12 Hz codec that never emits the end-of-speech token.
                for _ in range(kwargs["max_new_tokens"] if kwargs["speaker"] == "Ryan" else 1):
                    yield np.full(1920, 0.25), 24000, None
            finally:
                closed.append(kwargs["speaker"])

        speaker = QwenSpeech.__new__(QwenSpeech)
        speaker.engine = Mock(generate_custom_voice_streaming=generate)
        client = await self.client(speech_app(speaker, "qwen", "Serena", speakers=["Ryan"]))
        payload = {"input": "3加5等于8。", "model": "qwen", "voice": "Ryan"}
        pcm = dict(payload, response_format="pcm", stream=True)
        with self.assertLogs(QwenSpeech.__module__, level="WARNING") as log:
            async with client.post("/v1/audio/speech", json=payload) as response:
                self.assertEqual(response.status, 502)
            async with client.post("/v1/audio/speech", json=pcm) as response:
                self.assertEqual(response.status, 200)
                with self.assertRaises(ClientPayloadError):
                    await response.read()
        self.assertEqual([r.getMessage() for r in log.records],
                         ["Qwen3-TTS speech duration limit exceeded (5920 ms)"] * 2)
        async with client.post("/v1/audio/speech", json=dict(pcm, voice="Serena")) as response:
            self.assertEqual(len(await response.read()), 3840)
        self.assertEqual(closed, ["Ryan", "Ryan", "Serena"])
        self.assertEqual(limits, [75] * 3)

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
    def test_natural_stop_at_limit_preserves_the_last_sample(self):
        speaker = QwenSpeech.__new__(QwenSpeech)
        for text, steps in (("嗯", 55), ("天气晴朗适合出门。", 88), ("一" * 120, 750)):
            with self.subTest(steps=steps):
                def generate(max_new_tokens, expected=steps, **kwargs):
                    self.assertEqual(max_new_tokens, expected + 1)
                    yield np.full(1920 * expected, 0.25), 24000, None

                speaker.engine = Mock(generate_custom_voice_streaming=generate)
                chunks = list(speaker.chunks(text, "Serena", Event()))
                self.assertEqual(len(chunks[0][0]), steps * 3840)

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
    def test_fast_renderer_requires_cuda_and_256_before_loading_weights(self):
        from avatarrt.adapters.avatar.wav2lip.renderer import Wav2LipRenderer

        for device, size in (("default", 256), ("cuda", 96)):
            with self.assertRaisesRegex(ValueError, "CUDA"):
                Wav2LipRenderer(None, None, None, None, variant=size, device=device, precision="fp16")

    def test_folding_batch_statistics_preserves_skips_and_transposes(self):
        import torch
        from torch import nn
        from avatarrt.adapters.avatar.wav2lip.layers import Conv2d, Conv2dTranspose, fuse_batch_norm

        model = nn.Sequential(Conv2d(3, 3, 3, 1, 1, residual=True), Conv2dTranspose(3, 5, 3, 2, 1, 1)).eval()
        with torch.inference_mode():
            for layer in model:
                norm = layer.conv_block[1]
                norm.running_mean.uniform_(-1, 1)
                norm.running_var.uniform_(0.1, 2)
                norm.weight.uniform_(-1, 1)
                norm.bias.uniform_(-1, 1)
            x = torch.randn(2, 3, 12, 10)
            original = model(x)
            fuse_batch_norm(model)
            self.assertFalse(any(isinstance(module, nn.BatchNorm2d) for module in model.modules()))
            torch.testing.assert_close(model(x), original)
            model.to(dtype=torch.float16, memory_format=torch.channels_last)
            half = model(x.half()).float()
            self.assertEqual(half.shape, original.shape)
            torch.testing.assert_close(half, original, rtol=.01, atol=.01)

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
