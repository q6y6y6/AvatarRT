import asyncio
import base64
import json
import struct
import wave
from io import BytesIO
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
from aiohttp import ClientTimeout, web
from aiohttp.test_utils import TestClient, TestServer

from avatar_fixture import JPEG, render_avatar
from voice_fixture import Detector, VoiceGatewayTestCase
from avatarrt.__main__ import create_app
from avatarrt.adapters.contracts import RATE
from avatarrt.adapters.tts.http_speech import wav_to_pcm


def make_wav(rate=24000, pcm=None):
    buffer = BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        wav.writeframes(b"\x00\x20" * (rate // 5) if pcm is None else pcm)
    return buffer.getvalue()


class HTTPSpeechTests(VoiceGatewayTestCase):
    async def open_browser(self, handler, avatar_handler=render_avatar, *, tts_format="wav"):
        async def dialogue(request):
            question = (await request.json())["messages"][-1]["content"]
            payload = {"choices": [{"delta": {"content": question}, "finish_reason": "stop"}]}
            return web.Response(text=f"data: {json.dumps(payload)}\n\ndata: [DONE]\n\n",
                                content_type="text/event-stream")

        upstream = web.Application()
        upstream.router.add_post("/v1/chat/completions", dialogue)
        upstream.router.add_post("/v1/audio/speech", handler)
        upstream.router.add_post("/render", avatar_handler)
        server = TestServer(upstream)
        await server.start_server()
        self.addAsyncCleanup(server.close)
        recognizer = Mock(transcribe=AsyncMock(return_value="你好"))
        app = create_app(recognizer, Detector, llm_url=str(server.make_url("/v1/chat/completions")),
                         avatar_url=str(server.make_url("/")),
                         tts_model="test-model", tts_voice="Serena", tts_format=tts_format,
                         tts_url=str(server.make_url("/v1/audio/speech")))
        browser = TestClient(TestServer(app))
        await browser.start_server()
        self.addAsyncCleanup(browser.close)
        socket = await browser.ws_connect("/ws")
        await self.start_microphone(socket)
        return socket

    async def ask(self, socket, turn, *, stopped_turn=None):
        await self.ask_by_voice(socket, turn, "你好", stopped_turn=stopped_turn)
        first = await socket.receive_json(timeout=2)
        self.assertEqual((first["type"], first["turn"]), ("text", turn))
        return first["text"]

    async def assert_playable(self, socket, turn):
        offset = 0
        while True:
            event = await socket.receive_json(timeout=2)
            self.assertEqual(event["turn"], turn)
            if event["type"] == "end":
                break
            self.assertEqual(event["type"], "media")
            self.assertEqual(event["rate"], RATE)
            self.assertEqual(event["offset"], offset)
            self.assertEqual(base64.b64decode(event["jpeg"]), JPEG)
            pcm = base64.b64decode(event["pcm"])
            samples = np.frombuffer(pcm, dtype="<i2")
            self.assertEqual(len(samples), 882)
            self.assertAlmostEqual(float(np.median(samples)), 8192, delta=2)
            offset += len(pcm) // 2
        self.assertEqual(offset, 4410)
        self.assertEqual(offset / RATE, 4800 / 24000)

    async def test_http_voice_and_resampled_media(self):
        requests = []

        async def speech(request):
            requests.append(await request.json())
            return web.Response(body=make_wav(), content_type="audio/wav")

        socket = await self.open_browser(speech)
        phrase = await self.ask(socket, 1)
        await self.assert_playable(socket, 1)
        self.assertEqual(requests, [{
            "input": phrase, "model": "test-model", "voice": "Serena",
            "lang_code": "chinese", "response_format": "wav", "stream": False,
        }])
        self.assertEqual(wav_to_pcm(make_wav(RATE)), b"\x00\x20" * 4410)

    async def test_pcm24_speech_uses_only_portable_fields_and_checks_metadata(self):
        calls = []

        async def speech(request):
            calls.append(await request.json())
            headers = {"Content-Type": "audio/pcm"}
            if len(calls) == 1:
                headers["X-PCM-Rate"] = "16000"
            if len(calls) == 2:
                headers["Content-Type"] = "application/json"
            response = web.StreamResponse(headers=headers)
            await response.prepare(request)
            pcm = b"\x00\x20" * 4800
            await response.write(pcm[:301])
            await response.write(pcm[301:])
            return response

        socket = await self.open_browser(speech, tts_format="pcm-24k")
        for turn in (1, 2):
            await self.ask(socket, turn)
            self.assertEqual((await socket.receive_json(timeout=2))["type"], "error")
        phrase = await self.ask(socket, 3)
        await self.assert_playable(socket, 3)
        self.assertEqual(calls, [dict(input=phrase, model="test-model", voice="Serena", response_format="pcm")] * 3)

    def test_wav_limits_are_enforced_before_decoding(self):
        within_limit = make_wav(8000, b"\x00\x20" * (60 * 8000))
        too_long = make_wav(8000, b"\x00\x20" * (60 * 8000 + 1))
        high_rate = make_wav(192001)
        self.assertEqual(len(wav_to_pcm(within_limit)), 60 * 2 * RATE)
        self.assertTrue(wav_to_pcm(make_wav(192000)))
        with patch.object(wave.Wave_read, "readframes", side_effect=AssertionError("decoding too early")):
            for audio, cause in ((high_rate, "采样率"), (too_long, "超过"), (make_wav(pcm=b""), "空")):
                with self.subTest(cause=cause), self.assertRaisesRegex(ValueError, cause):
                    wav_to_pcm(audio)

    def test_wav_parser_maps_invalid_chunks_and_partial_samples_to_value_error(self):
        valid = make_wav()
        oversized_chunk = valid[:12] + b"JUNK" + struct.pack("<I", len(valid)) + valid[20:]
        for data in (b"", b"not a wave file", valid[:24], oversized_chunk, valid[:-1],
                     make_wav(pcm=b"odd")):
            with self.subTest(size=len(data)), self.assertRaises(ValueError):
                wav_to_pcm(data)
        with patch("wave.open", side_effect=struct.error("invalid chunk")), self.assertRaises(ValueError):
            wav_to_pcm(valid)

    def test_resample_keeps_audible_tone_and_filters_out_high_frequency(self):
        source_rate = 24000
        seconds = np.arange(source_rate) / source_rate
        for hz, expected_rms, tolerance in ((1000, 8485, 30), (11500, 0, 10)):
            with self.subTest(hz=hz):
                tone = (12000 * np.sin(2 * np.pi * hz * seconds)).astype("<i2")
                pcm = wav_to_pcm(make_wav(source_rate, tone.tobytes()))
                samples = np.frombuffer(pcm, dtype="<i2").astype(float)
                self.assertEqual(len(samples), RATE)
                # Measure the steady part of the tone, away from the WAV edges.
                rms = np.sqrt(np.mean(samples[2000:-2000] ** 2))
                self.assertAlmostEqual(rms, expected_rms, delta=tolerance)

    async def test_stop_closes_incomplete_response_and_allows_next_turn(self):
        started = asyncio.Event()
        disconnected = asyncio.Event()

        async def speech(request):
            if started.is_set():
                return web.Response(body=make_wav(), content_type="audio/wav")
            response = web.StreamResponse(headers={"Content-Type": "audio/wav"})
            await response.prepare(request)
            await response.write(make_wav()[:60])
            started.set()
            try:
                await asyncio.Future()
            finally:
                disconnected.set()

        socket = await self.open_browser(speech)
        await self.ask(socket, 1)
        await asyncio.wait_for(started.wait(), 2)
        await socket.send_json(dict(type="stop", turn=1))
        await asyncio.wait_for(disconnected.wait(), 2)
        await self.ask(socket, 2)
        await self.assert_playable(socket, 2)

    async def test_speech_onset_interrupts_synthesis_and_allows_next_utterance(self):
        started, disconnected = asyncio.Event(), asyncio.Event()

        async def speech(request):
            if started.is_set():
                return web.Response(body=make_wav(), content_type="audio/wav")
            started.set()
            try:
                await asyncio.Future()
            finally:
                disconnected.set()

        socket = await self.open_browser(speech)
        await self.ask(socket, 1)
        await asyncio.wait_for(started.wait(), 2)
        await self.ask(socket, 2, stopped_turn=1)
        await asyncio.wait_for(disconnected.wait(), 2)
        await self.assert_playable(socket, 2)

    async def test_truncated_disconnected_and_timed_out_requests_recover(self):
        calls = 0

        async def speech(request):
            nonlocal calls
            calls += 1
            if calls == 1:
                return web.Response(body=make_wav()[:-2], content_type="audio/wav")
            if calls == 2:
                request.transport.close()
            if calls == 3:
                await asyncio.Future()
            return web.Response(body=make_wav(), content_type="audio/wav")

        socket = await self.open_browser(speech)
        for turn, expected in enumerate(("无效音频", "连接中断", "响应超时"), start=1):
            with self.subTest(turn=turn):
                with patch("avatarrt.adapters.tts.http_speech.SPEECH_TIMEOUT", ClientTimeout(total=1)):
                    await self.ask(socket, turn)
                    error = await socket.receive_json(timeout=2)
                self.assertEqual((error["type"], error["turn"]), ("error", turn))
                self.assertIn(expected, error["text"])
        await self.ask(socket, 4)
        await self.assert_playable(socket, 4)

    async def test_renderer_disconnect_and_out_of_order_frame_recover(self):
        calls = 0

        async def speech(_request):
            return web.Response(body=make_wav(), content_type="audio/wav")

        async def avatar(request):
            nonlocal calls
            calls += 1
            if calls == 1:
                request.transport.close()
            if calls == 2:
                line = json.dumps({"type": "frame", "index": 1, "jpeg": base64.b64encode(JPEG).decode()})
                return web.Response(text=line + "\n", content_type="application/x-ndjson")
            return await render_avatar(request)

        socket = await self.open_browser(speech, avatar)
        for turn, expected in enumerate(("连接中断", "无效视频帧"), start=1):
            await self.ask(socket, turn)
            error = await socket.receive_json(timeout=2)
            self.assertEqual((error["type"], error["turn"]), ("error", turn))
            self.assertIn(expected, error["text"])
        await self.ask(socket, 3)
        await self.assert_playable(socket, 3)

    async def test_stop_closes_incomplete_avatar_response(self):
        started, disconnected = asyncio.Event(), asyncio.Event()

        async def speech(_request):
            return web.Response(body=make_wav(), content_type="audio/wav")

        async def avatar(request):
            if started.is_set():
                return await render_avatar(request)
            await request.read()
            response = web.StreamResponse(headers={"Content-Type": "application/x-ndjson"})
            await response.prepare(request)
            started.set()
            try:
                await asyncio.Future()
            finally:
                disconnected.set()

        socket = await self.open_browser(speech, avatar)
        await self.ask(socket, 1)
        await asyncio.wait_for(started.wait(), 2)
        await socket.send_json(dict(type="stop", turn=1))
        await asyncio.wait_for(disconnected.wait(), 2)
        await self.ask(socket, 2)
        await self.assert_playable(socket, 2)
