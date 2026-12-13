import wave
from io import BytesIO
from unittest import IsolatedAsyncioTestCase
from unittest.mock import Mock

import numpy as np
from aiohttp.test_utils import TestClient, TestServer

from avatarrt.adapters.tts.vits.worker import MODEL, create_app


class VitsTests(IsolatedAsyncioTestCase):
    async def client(self, **options):
        self.engine = Mock(num_speakers=174)
        self.engine.generate.return_value = Mock(samples=np.array([0.25, 0, -0.5]), sample_rate=8000)
        client = TestClient(TestServer(create_app(self.engine, **options)))
        await client.start_server()
        self.addAsyncCleanup(client.close)
        return client

    async def test_cpu_preset_is_shared_by_health_and_the_wav_service(self):
        with self.assertRaises(ValueError):
            create_app(Mock(num_speakers=8), voice="1", speakers=["8"])
        client = await self.client(voice="66", speakers=["0"])
        async with client.get("/health") as response:
            self.assertEqual(await response.json(), dict(ready=True, device="cpu", voice="66", model=MODEL))
        for voice in ("66", "0", "67", "174", -1, None, ["0"]):
            payload = {"voice": voice, "input": "你好", "model": MODEL}
            async with client.post("/v1/audio/speech", json=payload) as response:
                if voice not in ("66", "0"):
                    self.assertEqual(response.status, 400)
                    continue
                with wave.open(BytesIO(await response.read())) as audio:
                    self.assertEqual(audio.getparams()[:4], (1, 2, 8000, 3))
                self.assertEqual(self.engine.generate.call_args.kwargs["sid"], int(voice))
        self.assertEqual(self.engine.generate.call_count, 2)

    async def test_standalone_vits_keeps_existing_numeric_presets(self):
        client = await self.client()
        for voice in ("0", "173", "-1", "174", "abc"):
            payload = {"voice": voice, "input": "你好", "model": MODEL}
            async with client.post("/v1/audio/speech", json=payload) as response:
                self.assertEqual(response.status, 200 if voice in ("0", "173") else 400)
        self.assertEqual(self.engine.generate.call_count, 2)
