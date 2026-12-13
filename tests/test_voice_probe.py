"""Exercise the standalone client from outside the source tree against local fixtures."""
import asyncio
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
from time import monotonic
import unittest
from unittest.mock import AsyncMock, Mock, patch
import wave

from aiohttp import WSMsgType, web
from aiohttp.test_utils import TestServer

from avatar_fixture import FixtureAvatar, JPEG
from voice_fixture import Detector
from avatarrt.gateway import Services
from avatarrt.metrics import Metrics
from avatarrt.protocol import conversation

SCRIPT = Path(__file__).resolve().parents[1] / "examples/voice_probe.py"
spec = spec_from_file_location("voice_probe", SCRIPT)
probe = module_from_spec(spec)
spec.loader.exec_module(probe)
SPEECH = b"\x01\x00" + b"\x00\x10" * 511


class ProbeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.wav = Path(tmp.name) / "private-speech.wav"
        self.write(SPEECH + SPEECH[:58])

    def write(self, pcm, *, rate=16000):
        with wave.open(str(self.wav), "wb") as output:
            output.setparams((1, 2, rate, 0, "NONE", ""))
            output.writeframes(pcm)

    async def endpoint(self, handler):
        app = web.Application()
        app.router.add_get("/ws", handler)
        server = TestServer(app)
        await server.start_server()
        self.addAsyncCleanup(server.close)
        return server.port

    async def cli(self, port):
        process = await asyncio.create_subprocess_exec(
            sys.executable, "-I", str(SCRIPT), str(self.wav), "--port", str(port), "--speaker", "Test",
            cwd=self.wav.parent, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), 10)
        finally:
            if process.returncode is None:
                process.kill()
                await process.wait()
        return process.returncode, stdout.decode(), stderr.decode()

    async def test_cli_follows_live_protocol_and_playback_clock(self):
        metrics = Metrics()
        commands, packets = [], []

        class TraceSocket(web.WebSocketResponse):
            async def receive(self, *args, **kwargs):
                msg = await super().receive(*args, **kwargs)
                if msg.type == WSMsgType.TEXT:
                    commands.append((monotonic(), msg.json()))
                elif msg.type == WSMsgType.BINARY:
                    packets.append((monotonic(), msg.data))
                return msg

        class Engine:
            async def reply(self, question, history):
                yield "private answer"

            async def synthesize(self, text):
                yield bytes(1764) + b"\x00\x10" * (25 * 882 + 17)

        async def gateway(request):
            ws = TraceSocket()
            await ws.prepare(request)
            services = Services(Engine(), {"Default": None, "Test": Engine()}, FixtureAvatar())
            asr = Mock(transcribe=AsyncMock(return_value="private utterance"))
            await conversation(ws, services, asr, Detector, metrics, binary=request.query.get("media") == "binary")
            return ws

        code, out, err = await self.cli(await self.endpoint(gateway))
        self.assertEqual((code, err), (0, ""), err)
        self.assertNotIn("private", out)
        self.assertNotIn("127.0.0.1", out)
        report = json.loads(out)
        self.assertEqual((report["frames"], report["audio_ms"]), (27, 1040.8))
        self.assertLessEqual(0, report["transcript_ms"])
        self.assertLessEqual(report["transcript_ms"], report["first_media_ms"])
        self.assertLessEqual(report["first_media_ms"], report["first_audible_packet_ms"])
        self.assertEqual((metrics.completed, metrics.invalid), (1, 0))
        self.assertEqual([p for _, p in packets[:3]], [SPEECH, SPEECH[:58].ljust(1024, b"\0"), bytes(1024)])
        self.assertGreater(packets[2][0] - commands[0][0], 0.08)
        self.assertEqual(commands[1][1], dict(type="ask", turn=1, speaker="Test", voice=dict(capture=1, revision=2)))
        self.assertEqual([c for _, c in commands[2:-1]], [
            dict(type="media_progress", turn=1, offset=offset) for offset in
            [*(882 * n for n in range(1, 27)), 26 * 882 + 17]])
        self.assertEqual(commands[-1][1], dict(type="played", turn=1))
        self.assertGreater(commands[-1][0] - commands[1][0], 1.02)

    def test_wrong_wav_format_silence_and_truncation(self):
        self.write(SPEECH, rate=22050)
        with self.assertRaises(probe.ProbeError):
            probe.read_wav(self.wav)
        self.write(bytes(1024))
        with self.assertRaises(probe.ProbeError):
            probe.read_wav(self.wav)
        self.write(SPEECH)
        self.wav.write_bytes(self.wav.read_bytes()[:-2])
        with self.assertRaises(probe.ProbeError):
            probe.read_wav(self.wav)

    def test_malformed_packets_and_stale_offsets(self):
        packets = [b"", struct.pack("!IIII", 1, 0, 0, 2) + b"abnot-jpeg"]
        for header in [(2, 0, 0, 2), (1, 4, 0, 2), (1, 0, 1, 2), (1, 0, 0, 0), (1, 0, 0, 3), (1, 0, 0, 1766)]:
            packets.append(struct.pack("!IIII", *header) + bytes(header[-1]) + JPEG)
        for packet in packets:
            with self.assertRaises(probe.ProbeError):
                probe.audio(packet, 0, 0)

    async def test_missing_audio_never_reaches_played(self):
        for payload in (None, dict(type="media", turn=1), struct.pack("!IIII", 1, 0, 0, 2) + bytes(2) + JPEG):
            inbox = [dict(type="text", turn=1, text="answer"), payload, dict(type="end", turn=1)]
            messages = [Mock(type=WSMsgType.BINARY, data=item) if isinstance(item, bytes)
                        else Mock(type=WSMsgType.TEXT, data=json.dumps(item)) for item in inbox if item]
            socket = AsyncMock()
            socket.receive.side_effect = messages
            with self.assertRaises(probe.ProbeError):
                await probe.answer(socket)
            self.assertNotIn("played", [call.args[0]["type"] for call in socket.send_json.await_args_list])

    async def test_stale_transcript_does_not_send_ask(self):
        commands = []

        async def stale(request):
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            await ws.receive_json()
            for n, state in enumerate(("listening", "speaking", "recognizing", "transcript")):
                if n in (1, 2):
                    await ws.receive_bytes()
                await ws.send_json(dict(type="voice", state=state, capture=1, revision=(1, 2, 2, 1)[n], text="private"))
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    commands.append(msg.json())
            return ws

        with self.assertRaises(probe.ProbeError):
            await probe.probe(self.wav, await self.endpoint(stale))
        self.assertEqual(commands, [])

    async def test_unresponsive_peer_times_out(self):
        async def silent(request):
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            async for _ in ws:
                pass
            return ws

        with patch.object(probe, "RECEIVE_TIMEOUT", .05), self.assertRaises(TimeoutError):
            await probe.probe(self.wav, await self.endpoint(silent))

    async def test_cli_fails_without_exposing_server_details(self):
        async def fail(request):
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            await ws.receive_json()
            await ws.send_json(dict(type="error", text="private http://127.0.0.1/sensitive"))
            return ws

        code, out, err = await self.cli(await self.endpoint(fail))
        self.assertEqual((code, out), (1, ""))
        self.assertNotIn("private", err)
        self.assertNotIn("http", err)
