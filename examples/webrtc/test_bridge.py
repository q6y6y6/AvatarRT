"""Transport tests for the optional bridge, run from this directory."""
import asyncio
import json
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock

from aiohttp import WSMessage, WSMsgType, WSServerHandshakeError
from aiohttp.test_utils import TestClient, TestServer, unused_port

from server import controls, create_app, offer_from
from tracks import HEADER, SAMPLES, TICK, Playout


def packet(turn, offset, size=2 * TICK):
    return HEADER.pack(turn, offset, 18, size) + b"a" * size + b"jpeg"


class AudioTests(TestCase):
    def test_partial_final_tick_only_credits_real_samples(self):
        media = Playout()
        media.clear(4)
        media.push(packet(4, 0, TICK + 2))
        self.assertEqual(media.tick(), bytes(TICK))
        media.end()
        self.assertEqual(media.tick(), b"a" * TICK)
        self.assertEqual(media.tick(), b"aa" + bytes(TICK - 2))
        self.assertEqual(media.receipts.get_nowait(), (4, SAMPLES + 1, True))
        self.assertEqual(media.tick(), bytes(TICK))
        self.assertTrue(media.receipts.empty())

    def test_interrupt_discards_buffer_and_late_packets(self):
        media = Playout()
        media.clear(1)
        for index in range(4):
            media.push(packet(1, index * 2 * SAMPLES))
        self.assertEqual(media.tick(), b"a" * TICK)
        media.clear(2)
        media.push(packet(1, 8 * SAMPLES))
        self.assertEqual(media.tick(), bytes(TICK))
        self.assertIsNone(media.picture)
        self.assertEqual(media.input_offset, 0)
        for malformed in (packet(2, 1), packet(2, 0, 1), packet(2, 0)[:-4]):
            with self.assertRaises(ValueError):
                media.push(malformed)


def message(data):
    return WSMessage(WSMsgType.TEXT, json.dumps(data), "")


class ControlTests(IsolatedAsyncioTestCase):
    async def test_stale_interrupt_and_early_confirmation_cannot_end_the_current_turn(self):
        socket, gateway = AsyncMock(), AsyncMock()
        socket.receive.return_value = message({"type": "listen"})
        socket.__aiter__.return_value = [
            message({"type": "interrupt", "turn": 1}),
            message({"type": "played", "turn": 2}),
        ]
        ready, listening = asyncio.Event(), asyncio.Event()
        ready.set()
        media = Playout()
        media.clear(2)
        await controls(socket, gateway, media, listening, ready)
        self.assertEqual(media.turn, 2)
        gateway.send_json.assert_awaited_once_with({"type": "voice_start", "capture": 1})
        socket.__aiter__.return_value = [message({"type": "interrupt", "turn": 2})]
        await controls(socket, gateway, media, listening, ready)
        self.assertEqual(media.turn, 0)
        gateway.send_json.assert_awaited_with({"type": "stop", "turn": 2})

    async def test_close_during_negotiation_does_not_start_capture(self):
        socket, gateway = AsyncMock(), AsyncMock()
        socket.receive.return_value = WSMessage(WSMsgType.CLOSE, 1000, "")
        listening = asyncio.Event()
        await controls(socket, gateway, Playout(), listening, asyncio.Event())
        gateway.send_json.assert_not_called()
        self.assertFalse(listening.is_set())

    async def test_origin_and_missing_tracks(self):
        port = unused_port()
        client = TestClient(TestServer(create_app(port, 8765), port=port))
        async with client:
            with self.assertRaises(WSServerHandshakeError) as error:
                await client.ws_connect("/call", origin="http://localhost:8766")
            self.assertEqual(error.exception.status, 403)
        socket = AsyncMock()
        socket.receive_json.return_value = {"type": "offer", "sdp": "v=0\r\n"}
        with self.assertRaises(ValueError):
            await offer_from(socket)
