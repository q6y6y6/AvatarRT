import asyncio
import json
from importlib.util import find_spec
from threading import get_ident
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, skipUnless
from unittest.mock import patch

import numpy as np
from aiohttp import ClientPayloadError, WSMsgType, web
from aiohttp.test_utils import TestClient, TestServer

from avatarrt.adapters import worker
from avatarrt.adapters.avatar.phrase_service import create_app as phrase_app
from avatarrt.adapters.tts.qwen.worker import create_app as speech_app


class WorkerBackpressureTests(IsolatedAsyncioTestCase):
    async def client(self, app):
        client = TestClient(TestServer(app))
        await client.start_server()
        self.addAsyncCleanup(client.close)
        return client

    async def test_stalled_pcm_aborts_without_eof_and_releases_next_voice(self):
        calls = []

        def chunks(text, voice, cancelled):
            calls.append(("open", voice, get_ident()))
            try:
                yield b"ok", 24000
                if voice == "Serena":
                    yield b"stalls", 24000
            finally:
                calls.append(("close", voice, get_ident(), cancelled.is_set()))

        write = web.StreamResponse.write
        stalled = asyncio.Event()

        async def slow(response, data):
            if data == b"stalls":
                stalled.set()
                await asyncio.Future()
            await write(response, data)

        engine = SimpleNamespace(chunks=chunks)
        client = await self.client(speech_app(engine, "tts", "Serena", speakers=["Ryan"]))
        body = dict(input="你好", model="tts", voice="Serena", stream=True, response_format="pcm")
        with patch.object(worker, "WRITE_TIMEOUT", 0.1), patch.object(web.StreamResponse, "write", slow):
            async with asyncio.timeout(2):
                first = await client.post("/v1/audio/speech", json=body)
                await stalled.wait()
                self.assertEqual(await first.content.readexactly(2), b"ok")
                second = await client.post("/v1/audio/speech", json=dict(body, voice="Ryan"))
                self.assertEqual(await second.read(), b"ok")
                with self.assertRaises(ClientPayloadError):
                    await first.read()
        thread = calls[0][2]
        self.assertNotEqual(thread, get_ident())
        self.assertEqual(calls, [
            ("open", "Serena", thread), ("close", "Serena", thread, True),
            ("open", "Ryan", thread), ("close", "Ryan", thread, False),
        ])

    async def test_abandoned_phrase_releases_state_on_its_model_thread(self):
        calls = []

        def open_phrase(start):
            calls.append(("open", start, get_ident()))
            return SimpleNamespace(
                push=lambda pcm, final: iter([b"jpeg"]),
                close=lambda: calls.append(("close", start, get_ident())),
            )

        client = await self.client(phrase_app(SimpleNamespace(name="phrase", open=open_phrase)))
        with patch.object(worker, "PCM_IDLE_TIMEOUT", 0.1):
            async with asyncio.timeout(2):
                ws = await client.ws_connect("/render-stream?start_frame=3")
                response = await client.post("/render?start_frame=4", data=b"ab")
                events = [json.loads(line) async for line in response.content]
                self.assertEqual(events[-1], dict(type="done", frames=1))
                self.assertIn((await ws.receive()).type, (WSMsgType.CLOSED, WSMsgType.ERROR))
        thread = calls[0][2]
        self.assertNotEqual(thread, get_ident())
        self.assertEqual(calls, [
            ("open", 3, thread), ("close", 3, thread),
            ("open", 4, thread), ("close", 4, thread),
        ])

    async def test_next_pcm_can_pause_longer_than_the_write_deadline(self):
        phrase = SimpleNamespace(push=lambda pcm, final: iter(()), close=lambda: None)
        client = await self.client(phrase_app(SimpleNamespace(name="phrase", open=lambda start: phrase)))
        with patch.object(worker, "WRITE_TIMEOUT", 0.02):
            async with asyncio.timeout(2):
                ws = await client.ws_connect("/render-stream")
                await ws.send_bytes(b"ab")
                self.assertEqual(await ws.receive_str(), "ready")
                await asyncio.sleep(0.05)
                await ws.send_str("end")
                self.assertEqual(await ws.receive_str(), "done")
                await ws.close()

    @skipUnless(find_spec("torch") and find_spec("cv2"), "requires the renderer environment")
    async def test_wav2lip_can_render_next_stream_during_a_slow_http_write(self):
        from avatarrt.adapters.avatar.wav2lip.worker import create_app

        renderer = SimpleNamespace(
            prefetch_face=False, features=lambda pcm: None,
            melspectrogram=lambda samples: np.zeros((80, 16), dtype=np.float32),
            batch=lambda mel, start, first, count, **kwargs: [bytes([start])] * count,
        )
        client = await self.client(create_app(renderer))
        write = web.StreamResponse.write
        stalled, release = asyncio.Event(), asyncio.Event()

        async def slow(response, data):
            if json.loads(data)["type"] == "frame":
                stalled.set()
                await release.wait()
            await write(response, data)

        with patch.object(web.StreamResponse, "write", slow):
            async with asyncio.timeout(2):
                request = asyncio.ensure_future(client.post("/render?start_frame=1", data=b"ab"))
                try:
                    await stalled.wait()
                    ws = await client.ws_connect("/render-stream?start_frame=2")
                    await ws.send_bytes(b"cd")
                    self.assertEqual(await ws.receive_str(), "ready")
                    await ws.send_str("end")
                    self.assertEqual(await ws.receive_bytes(), bytes(4) + b"\x02")
                    self.assertEqual(await ws.receive_str(), "done")
                    await ws.close()
                finally:
                    release.set()
                    response = await request
                events = [json.loads(line) async for line in response.content]
                self.assertEqual(events[-1], dict(type="done", frames=1))
