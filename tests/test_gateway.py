"""Exercise the real gateway with independent, local model endpoints."""
import asyncio
import json
import socket
import struct
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from aiohttp import WSMsgType, WSServerHandshakeError, web
from aiohttp.test_utils import TestClient, TestServer

from avatar_fixture import JPEG, render_avatar
from voice_fixture import SILENCE, SPEECH
from avatarrt.__main__ import create_app, main, read_key, service_probe
from avatarrt.settings import prompt_text
from avatarrt.metrics import Latency
from avatarrt.adapters.contracts import INPUT_FRAME_SAMPLES, RATE


class Detector:
    def accept(self, pcm):
        return False, [pcm]


class GatewayTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.worker = web.Application()
        self.health = {"ready": True, "path": "/secret-models"}
        self.history = []
        self.synthesized = []

        async def health(_):
            return web.json_response(self.health)

        async def speech(request):
            body = await request.json()
            self.synthesized.append((body["input"], body["voice"]))
            return web.Response(body=b"\x40\x01" * 16, content_type="application/octet-stream",
                                headers={"X-PCM-Rate": str(RATE)})

        async def dialogue(request):
            messages = (await request.json())["messages"]
            self.history.append([m["content"] for m in messages[1:]])
            delta = {"content": "收到" + messages[-1]["content"]}
            event = json.dumps({"choices": [{"delta": delta}]})
            return web.Response(text=f"data: {event}\n\ndata: [DONE]\n\n", content_type="text/event-stream")

        self.worker.router.add_get("/health", health)
        self.worker.router.add_post("/dialogue", dialogue)
        self.worker.router.add_post("/speech", speech)
        self.worker.router.add_post("/render", render_avatar)

    async def gateway(self, *, prepare_response=None, **options):
        server = TestServer(self.worker)
        await server.start_server()
        self.addAsyncCleanup(server.close)
        recognizer = Mock()

        async def recognize(pcm):
            await asyncio.sleep(0)
            return "语音甲" if pcm[0] > 0 else "语音乙"

        self.recognizer = recognizer
        recognizer.transcribe = recognize
        url = str(server.make_url("/")).rstrip("/")
        app = create_app(recognizer, Detector, llm_url=url + "/dialogue", avatar_url=url,
                         tts_model="local", tts_voice="test", tts_url=url + "/speech",
                         tts_format="pcm", buffer_ms=160, **options)
        if prepare_response:
            app.on_response_prepare.append(prepare_response)
        client = TestClient(TestServer(app))
        await client.start_server()
        self.addAsyncCleanup(client.close)
        return client

    async def test_probes_and_metrics_do_not_publish_model_details(self):
        client = await self.gateway()
        health = await client.get("/health")
        self.assertEqual((health.status, health.headers["Cache-Control"]), (200, "no-store"))
        r = await client.get("/ready")
        self.assertEqual(r.status, 200)
        self.assertNotIn("secret", await r.text())
        self.assertEqual((await r.json())["services"], {"avatar": True, "speech": True, "dialogue": True})
        caps = await (await client.get("/api/capabilities")).json()
        self.assertTrue(caps["voice"] and caps["binary_media"])
        self.assertFalse(caps["library"])
        self.assertEqual(caps["speakers"], [])
        self.assertEqual(caps["emotions"], [])
        self.assertEqual(caps["video_codec"], "jpeg")
        self.assertEqual((await client.get("/ws?media=vp8")).status, 400)
        self.assertEqual(caps["buffer_ms"], 160)
        self.health["ready"] = False
        self.assertEqual((await client.get("/ready")).status, 503)
        self.assertEqual((await client.get("/health")).status, 200)
        self.assertEqual((await client.get("/?buffer_ms=80")).url.query["buffer_ms"], "80")

    async def test_pause_selection_is_per_capture_and_never_sticks_to_the_default(self):
        quick, patient = Mock(side_effect=Detector), Mock(side_effect=Detector)
        client = await self.gateway(pause_detectors={390: quick, 550: Detector, 870: patient})
        caps = await (await client.get("/api/capabilities")).json()
        self.assertEqual(caps["voice_pause_ms"], [390, 550, 870])
        async with client.ws_connect("/ws") as ws:
            for capture, options in enumerate(({"pause_ms": 870}, {}, {"pause_ms": 390}, {"hold": True}), 1):
                await ws.send_json(dict(type="voice_start", capture=capture, **options))
                ready = await ws.receive_json(timeout=2)
                self.assertEqual((ready["capture"], ready["state"]), (capture, "listening"))
        quick.assert_called_once_with()
        patient.assert_called_once_with()

    async def test_unsupported_pause_or_manual_endpoint_conflict_closes_before_capture(self):
        factory = Mock(side_effect=Detector)
        client = await self.gateway(pause_detectors={550: factory})
        for options in ({"pause_ms": 390}, {"pause_ms": 550.0}, {"pause_ms": True}, {"pause_ms": None},
                        {"pause_ms": 550, "hold": True}):
            with self.subTest(options=options):
                async with client.ws_connect("/ws") as ws:
                    await ws.send_json(dict(type="voice_start", capture=1, **options))
                    self.assertEqual((await ws.receive(timeout=2)).data, 1008)
        factory.assert_not_called()

    async def test_voice_acknowledgements_are_opt_in_and_scoped_to_one_capture(self):
        client = await self.gateway()
        caps = await (await client.get("/api/capabilities")).json()
        self.assertTrue(caps["voice_ack"])
        self.assertEqual(caps["voice_pause_ms"], [])
        self.assertIs(caps["voice_hold"], True)
        block = bytes(2 * INPUT_FRAME_SAMPLES)
        with patch.object(Detector, "accept", return_value=(False, [])):
            async with client.ws_connect("/ws") as socket:
                for capture in (1, 2):
                    await socket.send_json(dict(type="voice_start", capture=capture, ack=True))
                    self.assertEqual((await socket.receive_json(timeout=1))["state"], "listening")
                    for expected in (0, 16, 32):
                        if expected:
                            for _ in range(16):
                                await socket.send_bytes(block)
                        self.assertEqual(await socket.receive_json(timeout=1),
                                         dict(type="voice_ack", capture=capture, frames=expected))
                    await socket.send_json(dict(type="voice_stop", capture=capture))
                    for _ in range(16):
                        await socket.send_bytes(block)
                await socket.send_json(dict(type="voice_start", capture=3))
                self.assertEqual((await socket.receive_json(timeout=1))["capture"], 3)
                for _ in range(32):
                    await socket.send_bytes(block)
                await socket.send_json(dict(type="voice_start", capture=4))
                self.assertEqual((await socket.receive_json(timeout=1))["capture"], 4)
                await socket.send_json(dict(type="voice_start", capture=5, ack="yes"))
                self.assertEqual((await socket.receive(timeout=1)).data, 1008)

    async def start_holding(self, ws, capture):
        await ws.send_json(dict(type="voice_start", hold=True, capture=capture, ack=True))
        event = await ws.receive_json(timeout=2)
        self.assertEqual((event["state"], event["capture"]), ("listening", capture))
        self.assertEqual(await ws.receive_json(timeout=2), dict(type="voice_ack", capture=capture, frames=0))

    async def test_hold_interrupts_only_on_speech_and_consumes_the_transcript_on_one_socket(self):
        client = await self.gateway(max_sessions=2)
        async with client.ws_connect("/ws") as ws, client.ws_connect("/ws") as other:
            await self.start_answer(ws)
            for expected in ("media", "end"):
                self.assertEqual((await ws.receive_json(timeout=2))["type"], expected)
            with patch.object(Detector, "accept", return_value=(False, [])):
                await self.start_holding(ws, 2)
                await ws.send_bytes(SILENCE)
                await ws.send_json(dict(type="voice_commit", capture=2))
                error = await ws.receive_json(timeout=2)
                self.assertEqual((error["state"], error["capture"], error["stopped"]), ("error", 2, True))

            await self.start_holding(ws, 3)
            await ws.send_bytes(SPEECH)
            speaking = await ws.receive_json(timeout=2)
            self.assertEqual((speaking["state"], speaking["stopped_turn"]), ("speaking", 1))
            await ws.send_json(dict(type="voice_commit", capture=2))
            for _ in range(15):
                await ws.send_bytes(SILENCE)
            self.assertEqual(await ws.receive_json(timeout=2), dict(type="voice_ack", capture=3, frames=16))
            await ws.send_bytes(SPEECH)
            for _ in range(2):
                await ws.send_json(dict(type="voice_commit", capture=3))
            for _ in range(16):
                await ws.send_bytes(SPEECH)  # Late frames must not create another utterance or ACK.
            for state in ("recognizing", "transcript"):
                event = await ws.receive_json(timeout=2)
                self.assertEqual((event["state"], event["capture"]), (state, 3))
            ref = dict(capture=3, revision=event["revision"])
            await other.send_json(dict(type="ask", voice=ref, turn=1))
            self.assertEqual((await other.receive_json(timeout=2))["type"], "error")
            await ws.send_json(dict(type="ask", voice=ref, turn=2))
            for expected in ("text", "media", "end"):
                event = await ws.receive_json(timeout=2)
                self.assertEqual((event["type"], event["turn"]), (expected, 2))
            await ws.send_json(dict(type="ask", voice=ref, turn=3))
            self.assertEqual((await ws.receive_json(timeout=2))["type"], "error")
            self.assertEqual(self.history, [["语音甲"], ["语音甲"]])

    async def test_hold_stop_and_quick_restart_ignore_late_transcripts(self):
        client = await self.gateway()
        started = asyncio.Event()
        calls = 0

        async def recognize(samples):
            nonlocal calls
            calls += 1
            if calls == 3:
                return "新录音"
            started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                return "迟到的转写"

        self.recognizer.transcribe = recognize
        async with client.ws_connect("/ws") as ws:
            for capture in (1, 2, 3):
                started.clear()
                await self.start_holding(ws, capture)
                await ws.send_bytes(SPEECH)
                self.assertEqual((await ws.receive_json(timeout=2))["state"], "speaking")
                await ws.send_json(dict(type="voice_commit", capture=capture))
                self.assertEqual((await ws.receive_json(timeout=2))["state"], "recognizing")
                if capture < 3:
                    await asyncio.wait_for(started.wait(), 2)
                if capture == 1:
                    await ws.send_json(dict(type="voice_stop", capture=1))
                    await ws.send_json(dict(type="voice_commit", capture=1))
            transcript = await ws.receive_json(timeout=2)
            self.assertEqual((transcript["text"], transcript["capture"]), ("新录音", 3))
            await ws.send_json(dict(type="voice_stop", capture=3))
            await ws.send_json(dict(type="ask", turn=1, voice=dict(capture=3, revision=transcript["revision"])))
            self.assertEqual((await ws.receive_json(timeout=2))["type"], "error")
            self.assertEqual(self.history, [])

    async def test_hold_validates_its_flag_and_ignores_commit_during_automatic_capture(self):
        client = await self.gateway()
        for invalid in (1, "true", None):
            async with client.ws_connect("/ws") as ws:
                await ws.send_json(dict(type="voice_start", capture=1, hold=invalid))
                self.assertEqual((await ws.receive(timeout=2)).data, 1008)
        async with client.ws_connect("/ws") as ws:
            await ws.send_json(dict(type="voice_start", capture=1, hold=False, ack=True))
            self.assertEqual((await ws.receive_json(timeout=2))["state"], "listening")
            self.assertEqual((await ws.receive_json(timeout=2))["frames"], 0)
            await ws.send_json(dict(type="voice_commit", capture=1))
            with patch.object(Detector, "accept", return_value=(False, [])):
                for _ in range(16):
                    await ws.send_bytes(SILENCE)
                self.assertEqual((await ws.receive_json(timeout=2))["frames"], 16)
            await ws.send_bytes(SPEECH)
            for state in ("speaking", "recognizing", "transcript"):
                self.assertEqual((await ws.receive_json(timeout=2))["state"], state)

    async def start_answer(self, ws):
        await ws.send_json(dict(type="voice_start", capture=1, ack=True))
        self.assertEqual((await ws.receive_json(timeout=2))["state"], "listening")
        self.assertEqual(await ws.receive_json(timeout=2), dict(type="voice_ack", capture=1, frames=0))
        await ws.send_bytes(b"\x00\x10" * INPUT_FRAME_SAMPLES)
        for state in ("speaking", "recognizing", "transcript"):
            event = await ws.receive_json(timeout=2)
            self.assertEqual(event["state"], state)
        message = dict(type="ask", turn=1, voice=dict(capture=1, revision=event["revision"]))
        await ws.send_json(message)
        self.assertEqual((await ws.receive_json(timeout=2))["type"], "text")
        return message

    async def test_duplicate_active_turn_cannot_emit_an_error_then_resume_playback(self):
        waiting = asyncio.Event()

        @web.middleware
        async def pause_speech(request, handler):
            if request.path == "/speech":
                waiting.set()
                await asyncio.Future()
            return await handler(request)

        self.worker.middlewares.append(pause_speech)
        client = await self.gateway()
        async with client.ws_connect("/ws") as ws:
            message = await self.start_answer(ws)
            await asyncio.wait_for(waiting.wait(), 2)
            await ws.send_json(message)
            self.assertEqual((await ws.receive(timeout=2)).data, 1008)

    async def test_expired_reference_does_not_reserve_a_new_turn_or_prevent_interruption(self):
        client = await self.gateway()
        async with client.ws_connect("/ws") as ws:
            message = await self.start_answer(ws)
            for expected in ("media", "end"):
                self.assertEqual((await ws.receive_json(timeout=2))["type"], expected)
            await ws.send_json(dict(message, turn=2))
            stale = await ws.receive_json(timeout=2)
            self.assertEqual((stale["type"], stale["turn"]), ("error", 2))

            # The first reply is still playing. A real second utterance can interrupt it.
            await ws.send_bytes(b"\x00\xf0" * INPUT_FRAME_SAMPLES)
            speaking = await ws.receive_json(timeout=2)
            self.assertEqual((speaking["state"], speaking["stopped_turn"]), ("speaking", 1))
            self.assertEqual((await ws.receive_json(timeout=2))["state"], "recognizing")
            current = await ws.receive_json(timeout=2)
            self.assertEqual(current["state"], "transcript")
            await ws.send_json(dict(type="ask", turn=2, voice=dict(capture=1, revision=current["revision"])))
            for expected in ("text", "media", "end"):
                event = await ws.receive_json(timeout=2)
                self.assertEqual((event["type"], event["turn"]), (expected, 2))
            self.assertEqual(self.history, [["语音甲"], ["语音乙"]])

    async def test_bad_microphone_frame_releases_speech_before_peer_replies_to_close(self):
        lock = asyncio.Lock()
        started, cancelled = asyncio.Event(), asyncio.Event()

        @web.middleware
        async def serialized_speech(request, handler):
            if request.path != "/speech":
                return await handler(request)
            async with lock:
                if not started.is_set():
                    started.set()
                    try:
                        await asyncio.Future()
                    finally:
                        cancelled.set()
                return await handler(request)

        self.worker.middlewares.append(serialized_speech)
        client = await self.gateway(max_sessions=2)
        with patch("avatarrt.gateway.CLOSE_TIMEOUT", 5):
            async with client.ws_connect("/ws") as first, client.ws_connect("/ws") as second:
                await self.start_answer(first)
                await asyncio.wait_for(started.wait(), 2)
                await first.send_bytes(b"!")
                await self.start_answer(second)
                await asyncio.wait_for(cancelled.wait(), 2)
                self.assertEqual((await second.receive_json(timeout=2))["type"], "media")
                self.assertEqual((await second.receive_json(timeout=2))["type"], "end")
                self.assertEqual((await first.receive(timeout=2)).data, 1008)

    async def test_bad_frame_with_unread_close_does_not_hold_last_slot(self):
        client = await self.gateway()
        with patch("avatarrt.gateway.CLOSE_TIMEOUT", .1):
            async with client.ws_connect("/ws") as first:
                await first.send_json(dict(type="voice_start", capture=1))
                await first.receive_json(timeout=2)
                await first.send_bytes(b"!")
                async with asyncio.timeout(2):
                    while (await (await client.get("/ready")).json())["sessions"]:
                        await asyncio.sleep(.01)
                async with client.ws_connect("/ws?portrait=1") as second:
                    self.assertEqual((await second.receive_json(timeout=2))["type"], "portrait")
                self.assertEqual((await first.receive(timeout=2)).data, 1008)

    async def test_shutdown_drops_queued_media_and_releases_portrait(self):
        await self.check_stalled_close(shutdown=True)

    async def test_oversized_frame_ends_a_stalled_session_and_releases_portrait(self):
        await self.check_stalled_close(shutdown=False)

    async def check_stalled_close(self, *, shutdown):
        transport = None
        released = asyncio.Event()

        async def limit_output(request, response):
            nonlocal transport
            if request.path == "/ws":
                transport = request.transport
                transport.get_extra_info("socket").setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 8192)

        async def portrait(request):
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            try:
                await ws.send_json({"name": "测试"})
                async for _ in ws:
                    pass
            finally:
                released.set()
            return ws

        async def frames(_avatar, blocks, phase):
            await anext(blocks)
            phase()
            for _ in range(25):
                yield bytes(1764), bytes(255 * 1024)

        self.worker.router.add_get("/portrait-session", portrait)
        client = await self.gateway(prepare_response=limit_output)
        with patch("avatarrt.session.render_phrase", frames), patch("avatarrt.gateway.CLOSE_TIMEOUT", .1):
            async with client.ws_connect("/ws?media=binary") as ws:
                await self.start_answer(ws)
                async with asyncio.timeout(3):
                    # Wait for a persistent backlog, not a frame in transit over loopback.
                    while True:
                        queued = transport.get_write_buffer_size()
                        await asyncio.sleep(.06)
                        if queued and transport.get_write_buffer_size() == queued:
                            break
                    if shutdown:
                        await client.server.app.shutdown()
                    else:
                        await ws.send_bytes(bytes(8193))
                    await released.wait()
                    while transport.get_write_buffer_size():
                        await asyncio.sleep(.01)
                    self.assertEqual((await (await client.get("/ready")).json())["sessions"], 0)
                    stats = await (await client.get("/metrics")).text()
                    self.assertIn("avatarrt_turns_abandoned_total 1\n", stats)
                    self.assertIn("avatarrt_turns_active 0\n", stats)

    async def test_readiness_requires_an_affirmative_signal(self):
        client = await self.gateway()
        for body in ({"status": "error"}, {"ready": "true"}, {"data": []}, {}, {"status": "ok", "ready": False}):
            self.health = body
            self.assertEqual((await client.get("/ready")).status, 503, body)
        for body in ({"model": "qwen"}, {"openapi": "3.0"}, {"data": [{"id": "default"}]}, {"status": "healthy"}):
            self.health = body
            self.assertEqual((await client.get("/ready")).status, 200, body)

    async def test_asr_failures_are_counted_without_disclosing_the_exception(self):
        client = await self.gateway()

        async def broken_asr(_):
            raise RuntimeError("/private/asr-model")

        self.recognizer.transcribe = broken_asr
        async with client.ws_connect("/ws") as socket:
            await socket.send_json({"type": "voice_start", "capture": 1})
            await socket.send_bytes(b"\x00\x10" * INPUT_FRAME_SAMPLES)
            for state in ("listening", "speaking", "recognizing", "error"):
                event = await socket.receive_json(timeout=2)
                self.assertEqual(event["state"], state)
                self.assertNotIn("private", str(event))
            metrics = await (await client.get("/metrics")).text()
            self.assertIn("avatarrt_errors_total 1\n", metrics)
            self.assertIn("avatarrt_turns_total 0\n", metrics)
            self.assertIn("avatarrt_turns_failed_total 0\n", metrics)
            self.assertNotIn("private", metrics)

    async def test_turn_outcomes_partition_concurrent_calls_and_exclude_expired_transcripts(self):
        fail_speech = False

        @web.middleware
        async def speech_status(request, handler):
            if fail_speech and request.path == "/speech":
                raise web.HTTPServiceUnavailable()
            return await handler(request)

        self.worker.middlewares.append(speech_status)
        client = await self.gateway(max_sessions=4)

        async def outcomes(*, played=0, interrupted=0, failed=0, abandoned=0, active=0, errors=0, timeouts=0):
            report = await (await client.get("/metrics")).text()
            self.assertNotIn("private", report)
            self.assertIn(f"avatarrt_errors_total {errors}\n", report)
            self.assertIn(f"avatarrt_voice_ack_timeouts_total {timeouts}\n", report)
            self.assertIn(f"avatarrt_turns_total {played + interrupted + failed + abandoned + active}\n", report)
            self.assertIn(f"avatarrt_turns_played_total {played}\n", report)
            self.assertIn(f"avatarrt_turns_interrupted_total {interrupted}\n", report)
            self.assertIn(f"avatarrt_turns_failed_total {failed}\n", report)
            self.assertIn(f"avatarrt_turns_abandoned_total {abandoned}\n", report)
            self.assertIn(f"avatarrt_turns_active {active}\n", report)

        async with (
            client.ws_connect("/ws") as played,
            client.ws_connect("/ws") as stopped,
            client.ws_connect("/ws") as dropped,
            client.ws_connect("/ws") as broken,
        ):
            sockets = (played, stopped, dropped)
            messages = await asyncio.gather(*(self.start_answer(ws) for ws in sockets))
            for ws in sockets:
                for kind in ("media", "end"):
                    self.assertEqual((await ws.receive_json(timeout=2))["type"], kind)
            await played.send_json(dict(messages[0], turn=2))
            self.assertEqual((await played.receive_json(timeout=2))["type"], "error")
            await outcomes(active=3, errors=1)

            for ws, command in ((played, "played"), (stopped, "stop")):
                for _ in range(2):
                    await ws.send_json(dict(type=command, turn=1))
                await ws.send_json(dict(type="voice_start", capture=2))
                self.assertEqual((await ws.receive_json(timeout=2))["state"], "listening")
            fail_speech = True
            with self.assertLogs("avatarrt.session", "WARNING"):
                await self.start_answer(broken)
                self.assertEqual((await broken.receive_json(timeout=2))["type"], "error")
            await outcomes(played=1, interrupted=1, failed=1, active=1, errors=2)
            await dropped.close(code=4008, message=b"private details")
        await outcomes(played=1, interrupted=1, failed=1, abandoned=1, errors=2, timeouts=1)

    async def test_provider_tokens_only_reach_the_selected_model_request(self):
        requests, roles = [], []

        @web.middleware
        async def capture(request, handler):
            requests.append((request.path, request.headers.get("Authorization")))
            if request.path == "/dialogue":
                roles.append((await request.json())["messages"][0])
            return await handler(request)

        self.worker.middlewares.append(capture)
        client = await self.gateway(llm_key="llm-test", tts_key="speech-test", system_prompt="只用一句话回应。")
        for url in ("/ready", "/api/capabilities", "/metrics"):
            body = await (await client.get(url)).text()
            for private in ("llm-test", "speech-test", "只用一句话回应"):
                self.assertNotIn(private, body)
        async with client.ws_connect("/ws") as socket:
            await socket.send_json({"type": "voice_start", "capture": 1})
            await socket.send_bytes(b"\x00\x10" * INPUT_FRAME_SAMPLES)
            for _ in range(4):
                transcript = await socket.receive_json(timeout=2)
            await socket.send_json(dict(type="ask", turn=1,
                                        voice=dict(capture=1, revision=transcript["revision"])))
            for event in ("text", "media", "end"):
                self.assertEqual((await socket.receive_json(timeout=2))["type"], event)
        self.assertEqual(roles, [{"role": "system", "content": "只用一句话回应。"}])
        self.assertEqual([(path, auth) for path, auth in requests if auth],
                         [("/dialogue", "Bearer llm-test"), ("/speech", "Bearer speech-test")])

    def test_only_explicit_same_origin_health_targets_use_auth(self):
        headers = {"Authorization": "Bearer token"}
        endpoint = "https://llm.test/v1/chat/completions"
        for health in (None, "http://llm.test/health", "https://llm.test:8443/h", "https://metrics.test/h"):
            self.assertIsNone(service_probe(endpoint, health, headers)[1])
        self.assertEqual(service_probe(endpoint, "https://llm.test/v1/models", headers)[1], headers)

    def test_read_private_configuration(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "private"
            path.write_text("token-123\n")
            self.assertEqual(read_key(path), "token-123")
            for bad in ("  ", "a\nb", "key: token", "a" * 8193, "bad\x00key", "角色"):
                path.write_text(bad)
                with self.assertRaises(ValueError):
                    read_key(path)
            path.write_text("\ufeff请用日常中文交流。\n")
            self.assertEqual(prompt_text(path), "请用日常中文交流。")
            for bad in (" \n", "问" * 4097):
                path.write_text(bad)
                with self.assertRaises(ValueError):
                    prompt_text(path)

    async def test_reserved_handshake_is_counted_and_disconnect_releases_capacity(self):
        loading, loaded = asyncio.Event(), asyncio.Event()

        async def worker(request):
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            loading.set()
            await loaded.wait()
            await ws.send_json({"name": "测试"})
            async for _ in ws:
                pass
            return ws

        self.worker.router.add_get("/portrait-session", worker)
        client = await self.gateway()
        async with client.ws_connect("/ws?portrait=1") as first:
            await asyncio.wait_for(loading.wait(), 2)
            try:
                async with client.ws_connect("/ws") as refused:
                    self.assertEqual((await refused.receive(timeout=2)).data, 1013)
            finally:
                loaded.set()
            self.assertEqual((await first.receive_json(timeout=2))["portrait"]["name"], "测试")
        async with asyncio.timeout(2):
            while (await (await client.get("/ready")).json())["sessions"]:
                await asyncio.sleep(.01)
        async with client.ws_connect("/ws?portrait=1") as new:
            self.assertEqual((await new.receive_json(timeout=2))["type"], "portrait")
        self.assertIn("avatarrt_sessions_refused_total 1\n", await (await client.get("/metrics")).text())

    async def test_cancelled_dial_releases_the_slot_before_the_portrait_is_ready(self):
        waiting, left = asyncio.Event(), asyncio.Event()

        async def worker(request):
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            if waiting.is_set():
                await ws.send_json({"name": "下一位"})
            waiting.set()
            try:
                await ws.receive()
            finally:
                left.set()
            return ws

        self.worker.router.add_get("/portrait-session", worker)
        client = await self.gateway()
        first = await client.ws_connect("/ws?portrait=1")
        await asyncio.wait_for(waiting.wait(), 2)
        await asyncio.wait_for(first.close(), 2)
        await asyncio.wait_for(left.wait(), 2)
        async with asyncio.timeout(2):
            while (await (await client.get("/ready")).json())["sessions"]:
                await asyncio.sleep(.01)
        async with client.ws_connect("/ws?portrait=1") as second:
            self.assertEqual((await second.receive_json(timeout=2))["portrait"]["name"], "下一位")
        metrics = await (await client.get("/metrics")).text()
        self.assertIn("avatarrt_sessions_total 1\n", metrics)
        self.assertIn("avatarrt_sessions_refused_total 0\n", metrics)

    async def test_early_start_and_pcm_follow_the_portrait_in_order(self):
        ready = asyncio.Event()

        async def worker(request):
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            await ready.wait()
            await ws.send_json({"name": "测试"})
            await ws.receive()
            return ws

        self.worker.router.add_get("/portrait-session", worker)
        client = await self.gateway()
        async with client.ws_connect("/ws?portrait=1") as ws:
            await ws.send_json(dict(type="voice_start", capture=1, ack=True))
            await ws.send_bytes(SPEECH)
            ready.set()
            self.assertEqual((await ws.receive_json(timeout=2))["type"], "portrait")
            self.assertEqual((await ws.receive_json(timeout=2))["state"], "listening")
            self.assertEqual((await ws.receive_json(timeout=2))["frames"], 0)
            self.assertEqual((await ws.receive_json(timeout=2))["state"], "speaking")

    async def test_stalled_portrait_and_worker_lost_are_bounded(self):
        blocked = True

        async def worker(request):
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            if not blocked:
                await ws.send_json({"name": "测试"})
                await ws.close()
            async for _ in ws:
                pass
            return ws

        self.worker.router.add_get("/portrait-session", worker)
        client = await self.gateway()
        with patch("avatarrt.gateway.OPEN_TIMEOUT", .1):
            async with client.ws_connect("/ws") as ws:
                self.assertEqual((await ws.receive(timeout=2)).data, 1011)
        blocked = False
        async with client.ws_connect("/ws?portrait=1") as ws:
            self.assertEqual((await ws.receive_json(timeout=2))["type"], "portrait")
            self.assertEqual((await ws.receive(timeout=2)).data, 1011)

    async def test_relative_buffer_redirect_preserves_the_page_and_query(self):
        client = await self.gateway()
        response = await client.get("/?media=json", allow_redirects=False)
        self.assertEqual(response.status, 302)
        self.assertEqual(response.headers["Location"], "?media=json&buffer_ms=160")

    async def test_disabled_library_has_no_routes_or_upstream_listing(self):
        requests = []

        async def listing(request):
            requests.append(request.method)
            return web.json_response({"items": []})

        self.worker.router.add_route("*", "/api/avatars", listing)
        client = await self.gateway(library=False)
        self.assertFalse((await (await client.get("/api/capabilities")).json())["library"])
        for method, url in (("GET", "/api/avatars"), ("POST", "/api/avatars"),
                            ("PUT", "/api/avatars/next"), ("GET", "/api/avatar-jobs/" + "a" * 32)):
            self.assertEqual((await client.request(method, url)).status, 404)
        self.assertEqual(requests, [])
        async with client.ws_connect("/ws?portrait=1") as socket:
            self.assertEqual((await socket.receive_json(timeout=2))["type"], "portrait")

    async def test_only_one_time_transcripts_can_start_a_turn(self):
        client = await self.gateway()
        ref = {"capture": 1, "revision": 2}
        for fields in ({"text": "冒充问题"}, {"voice": ref, "text": "冒充问题"},
                       {"voice": ref, "expressions": [{"emotion": "sad"}]},
                       {"voice": ref, "speaker": "Unknown"}, {"voice": ref, "speaker": []},
                       {"voice": dict(ref, text="冒充问题")}, {"voice": {"capture": 1, "revision": True}}):
            async with client.ws_connect("/ws") as socket:
                await socket.send_json(dict(type="ask", turn=1, **fields))
                self.assertEqual((await socket.receive(timeout=2)).data, 1008)
        async with client.ws_connect("/ws") as socket:
            await socket.send_json(dict(type="ask", turn=1, voice=ref))
            self.assertEqual((await socket.receive_json(timeout=2))["type"], "error")
        self.assertEqual(self.history, [])

    async def test_external_origin_is_explicit_and_invalid_requests_do_not_consume_capacity(self):
        client = await self.gateway(public_origin="https://avatar.example.org")
        with self.assertRaises(WSServerHandshakeError) as denied:
            await client.ws_connect("/ws", origin="https://wrong.example.org")
        self.assertEqual(denied.exception.status, 403)
        self.assertEqual((await client.get("/ws")).status, 400)
        self.assertEqual((await client.get("/ws?media=invalid")).status, 400)
        async with client.ws_connect("/ws", origin="https://avatar.example.org") as socket:
            await socket.send_json({"type": "voice_start", "capture": True})
            self.assertEqual((await socket.receive(timeout=2)).data, 1008)

    async def test_vp8_is_negotiated_per_socket_and_restarts_after_interruption(self):
        with patch("avatarrt.__main__.check_vp8") as available:
            client = await self.gateway(video_codec="vp8", max_sessions=2)
            available.assert_called_once()
        caps = await (await client.get("/api/capabilities")).json()
        self.assertEqual(caps["video_codec"], "vp8")

        async def ask(ws, turn):
            await ws.send_json(dict(type="voice_start", capture=turn))
            await ws.send_bytes(b"\x00\x10" * INPUT_FRAME_SAMPLES)
            for _ in range(4):
                result = await ws.receive_json(timeout=2)
            await ws.send_json(dict(type="ask", turn=turn,
                                    voice=dict(capture=turn, revision=result["revision"])))
            self.assertEqual((await ws.receive_json(timeout=2))["type"], "text")
            packet = await ws.receive_bytes(timeout=2)
            self.assertEqual(packet[:48], struct.pack("!IIII", turn, 0, 0, 32) + b"\x40\x01" * 16)
            self.assertEqual((await ws.receive_json(timeout=2))["type"], "end")
            return packet[48:]

        with patch("avatarrt.gateway.VP8Encoder") as encoder:
            encoder.side_effect = [Mock(encode=Mock(return_value=image)) for image in (b"key1", b"key2")]
            async with client.ws_connect("/ws?media=vp8") as video, client.ws_connect("/ws?media=binary") as jpeg:
                self.assertEqual(await ask(video, 1), b"key1")
                await video.send_json(dict(type="stop", turn=1))
                self.assertEqual(await ask(jpeg, 1), JPEG)
                self.assertEqual(await ask(video, 2), b"key2")
            self.assertEqual(encoder.call_count, 2)

    async def test_vp8_playback_continues_when_the_default_executor_is_busy(self):
        with patch("avatarrt.__main__.check_vp8"):
            client = await self.gateway(video_codec="vp8")
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        release = Event()
        with patch("avatarrt.gateway.VP8Encoder") as encoder:
            encoder.return_value.encode.return_value = b"key"
            async with client.ws_connect("/ws?media=vp8") as video:
                await video.send_json(dict(type="voice_start", capture=1))
                await video.send_bytes(SPEECH)
                for _ in range(4):
                    result = await video.receive_json(timeout=2)
                # File I/O and detector setup use the default executor.
                busy = loop.run_in_executor(None, release.wait, 5)
                try:
                    await video.send_json(dict(type="ask", turn=1,
                                               voice=dict(capture=1, revision=result["revision"])))
                    self.assertEqual((await video.receive_json(timeout=2))["type"], "text")
                    self.assertTrue((await video.receive_bytes(timeout=2)).endswith(b"key"))
                finally:
                    release.set()
                    await busy

    async def test_expression_schedule_is_local_to_each_turn_and_never_spoken(self):
        received, prior = [], []

        @web.middleware
        async def capture(request, handler):
            if request.path == "/render":
                received.append(json.loads(request.query.get("expression", "null")))
                prior.append(json.loads(request.query.get("previous_expression", "null")))
            return await handler(request)

        self.worker.middlewares.append(capture)
        client = await self.gateway(avatar_emotions=True)
        caps = await (await client.get("/api/capabilities")).json()
        self.assertIn("happy", caps["emotions"])
        plan = [{"emotion": "happy", "strength": .5}, {"mix": {"sad": .5, "fear": .5}, "strength": 1}]

        question = "这是第一个句段。这是第二个句段。这是第三个句段。"

        async def recognize(_):
            return question

        self.recognizer.transcribe = recognize
        async with client.ws_connect("/ws") as ws:
            for turn in (1, 2):
                await ws.send_json(dict(type="voice_start", capture=turn))
                await ws.receive_json(timeout=2)
                await ws.send_bytes(b"\x00\x10" * INPUT_FRAME_SAMPLES)
                for state in ("speaking", "recognizing", "transcript"):
                    event = await ws.receive_json(timeout=2)
                    self.assertEqual(event["state"], state)
                ask = dict(type="ask", turn=turn, voice=dict(capture=turn, revision=event["revision"]))
                if turn == 1:
                    ask["expressions"] = plan
                await ws.send_json(ask)
                for kind in ["text", "media"] * 3 + ["end"]:
                    self.assertEqual((await ws.receive_json(timeout=2))["type"], kind)
                await ws.send_json(dict(type="played", turn=turn))
        self.assertEqual(received, [*plan, plan[-1], None, None, None])
        self.assertEqual(prior, [None, *plan, None, None, None])
        self.assertEqual("".join(text for text, _ in self.synthesized), ("收到" + question) * 2)
        self.assertEqual(self.history[-1][1], "收到" + question)

    async def test_simultaneous_voice_turns_isolate_history_and_use_both_encodings(self):
        client = await self.gateway(max_sessions=2, tts_speakers=("Ryan", "Vivian", "Ryan"))
        caps = await (await client.get("/api/capabilities")).json()
        self.assertEqual(caps["speakers"], ["test", "Ryan", "Vivian"])

        async def ask(ws, turn, positive, binary):
            await ws.send_json({"type": "voice_start", "capture": turn})
            self.assertEqual((await ws.receive_json(timeout=2))["state"], "listening")
            await ws.send_bytes((b"\x00\x10" if positive else b"\x00\xf0") * INPUT_FRAME_SAMPLES)
            for state in ("speaking", "recognizing", "transcript"):
                event = await ws.receive_json(timeout=2)
                self.assertEqual(event["state"], state)
            question = "语音甲" if positive else "语音乙"
            self.assertEqual(event["text"], question)
            message = dict(type="ask", turn=turn, voice=dict(capture=turn, revision=event["revision"]))
            if positive:
                message["speaker"] = "Ryan" if turn == 1 else "Vivian"
            await ws.send_json(message)
            self.assertEqual((await ws.receive_json(timeout=2))["text"], "收到" + question)
            packet = await ws.receive(timeout=2)
            if binary:
                self.assertEqual(packet.type, WSMsgType.BINARY)
                self.assertEqual(packet.data, struct.pack("!IIII", turn, 0, 0, 32) + b"\x40\x01" * 16 + JPEG)
            else:
                self.assertEqual(packet.json()["type"], "media")
            self.assertEqual((await ws.receive_json(timeout=2))["type"], "end")
            await ws.send_json(dict(type="played", turn=turn))

        async with client.ws_connect("/ws?media=binary") as first, client.ws_connect("/ws") as second:
            for turn in (1, 2):
                await asyncio.gather(ask(first, turn, True, True), ask(second, turn, False, False))
            self.assertCountEqual(self.synthesized, [
                ("收到语音甲", "Ryan"), ("收到语音甲", "Vivian"), ("收到语音乙", "test"), ("收到语音乙", "test"),
            ])
            self.assertCountEqual(self.history, [
                ["语音甲"], ["语音乙"], ["语音甲", "收到语音甲", "语音甲"], ["语音乙", "收到语音乙", "语音乙"],
            ])
            for ws in (first, second):
                await ws.send_json(dict(type="voice_start", capture=3))
                await ws.receive_json(timeout=2)
            metrics = await (await client.get("/metrics")).text()
            for stage in ("first_frame", "first_phrase", "transcription"):
                self.assertIn(f"avatarrt_{stage}_seconds_count 4\n", metrics)
            self.assertIn("avatarrt_turns_played_total 4\n", metrics)
            self.assertNotIn("语音", metrics)

    def test_latency_buckets_are_cumulative_and_include_exact_boundaries(self):
        metric = Latency()
        for seconds in (.1, .11, 10, 12):
            metric.observe(seconds)
        lines = metric.prometheus("first_frame", "First media").splitlines()
        for bound, expected in (("0.05", 0), ("0.1", 1), ("0.2", 2), ("10", 3), ("+Inf", 4)):
            self.assertIn(f'avatarrt_first_frame_seconds_bucket{{le="{bound}"}} {expected}', lines)
        self.assertIn("avatarrt_first_frame_seconds_count 4", lines)
        self.assertIn("avatarrt_first_frame_seconds_sum 22.210000", lines)

    def test_cli_rejects_invalid_limits_or_origins_before_opening_models(self):
        args = ["--tts-model", "m", "--tts-voice", "v", "--tts-url", "http://local/s",
                "--avatar-url", "http://local", "--asr-model-dir", ".", "--vad-model", "missing"]
        for key, value in [("--max-sessions", "0"), ("--max-sessions", "33"), ("--port", "0"),
                           ("--public-origin", "https://example.org/path"), ("--public-origin", "invalid")]:
            with self.subTest(value=value), patch("avatarrt.__main__.validate_vad_model") as load, \
                    patch("sys.stderr"), self.assertRaises(SystemExit) as error:
                try:
                    main([*args, key, value])
                finally:
                    load.assert_not_called()
            self.assertEqual(error.exception.code, 2)
