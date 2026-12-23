import unittest
from unittest.mock import Mock

from aiohttp.test_utils import TestClient, TestServer
import numpy as np

from avatarrt.adapters.tts.http_speech import HTTPSpeech
from avatarrt.adapters.tts.indextts.worker import MODEL, VOICE, create_app, synthesize


class IndexSpeechTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.model = Mock()
        self.samples = np.arange(2000, dtype=np.int16)[:, None]
        self.model.infer.return_value = (22050, self.samples)
        self.client = TestClient(TestServer(create_app(self.model, "speaker.wav")))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)

    async def test_gateway_receives_raw_samples_after_warmup(self):
        state = await (await self.client.get("/health")).json()
        self.assertEqual(state["voice"], "SSB0005_v1")
        speech = HTTPSpeech(self.client.session, self.client.make_url("/v1/audio/speech"), MODEL, VOICE)
        for text in ("欢迎来到这里。", "请坐。"):
            blocks = [block async for block in speech.synthesize(text)]
            self.assertEqual(b"".join(blocks), self.samples.tobytes())
            self.assertEqual(self.model.infer.call_args.kwargs["text"], text)
            self.assertEqual(self.model.infer.call_args.kwargs["spk_audio_prompt"], "speaker.wav")
        self.assertEqual(self.model.infer.call_count, 3)

    async def test_rejects_invalid_requests_before_inference(self):
        valid = dict(input="你好", model=MODEL, voice=VOICE)
        for bad in (dict(input=" "), dict(input="文"*513), dict(voice="../other"), dict(model="base"),
                    dict(stream=True), dict(response_format="pcm"), dict(lang_code="english")):
            async with self.client.post("/v1/audio/speech", json=valid | bad) as response:
                self.assertEqual(response.status, 400)
        self.model.infer.assert_called_once()

    async def test_bad_native_audio(self):
        for rate, samples in ((16000, self.samples), (22050, self.samples[:0]),
                              (22050, self.samples.astype(float)), (22050, self.samples.reshape(-1, 2))):
            self.model.infer.return_value = rate, samples
            with self.assertRaises(ValueError):
                synthesize(self.model, "speaker.wav", "测试")
