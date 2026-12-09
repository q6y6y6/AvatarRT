import asyncio
import json
import unittest
from unittest.mock import Mock, patch

from aiohttp import ClientSession, web
from aiohttp.test_utils import TestClient, TestServer

from avatarrt.__main__ import create_app
from avatar_fixture import FixtureAvatar, render_avatar
from avatarrt.adapters.dialogue.http_dialogue import HTTPDialogue
from avatarrt.session import Session


async def send_chunk(response, text, finish=None):
    data = {"choices": [{"delta": {"content": text}, "finish_reason": finish}]}
    await response.write(f"data: {json.dumps(data, ensure_ascii=False)}\n\n".encode())


class HTTPDialogueTests(unittest.IsolatedAsyncioTestCase):
    async def upstream(self, handler):
        app = web.Application()
        app.router.add_post("/v1/chat/completions", handler)
        app.router.add_post("/render", render_avatar)
        server = TestServer(app)
        await server.start_server()
        self.addAsyncCleanup(server.close)
        return str(server.make_url("/v1/chat/completions"))

    async def adapter(self, handler):
        url = await self.upstream(handler)
        client = ClientSession()
        self.addAsyncCleanup(client.close)
        return HTTPDialogue(client, url, "test-model")

    async def test_completed_history_and_streamed_phrase_boundaries(self):
        bodies = []

        async def respond(request):
            bodies.append(await request.json())
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await response.write(b": keepalive\r\n\r\n")
            prefix = 'data: {"choices":[\ndata: {"delta":{"content":"这是第一段自然'.encode()
            await response.write(prefix[:-1])
            await response.write(prefix[-1:] + b'"}}]}\n\n')
            await send_chunk(response, "的回答。还有")
            await send_chunk(response, "一句简短结尾", "stop")
            await response.write(b"data: [DONE]\n\n")
            return response

        dialogue = await self.adapter(respond)
        phrases = [text async for text in dialogue.reply("继续", (("先前问题", "先前回答"),))]
        self.assertEqual(phrases, ["这是第一段自然的回答。", "还有一句简短结尾"])
        self.assertEqual(len(bodies), 1)
        self.assertEqual(bodies[0]["model"], "test-model")
        self.assertEqual(bodies[0]["max_tokens"], 160)
        self.assertTrue(bodies[0]["stream"])
        self.assertEqual(bodies[0]["messages"][1:], [
            {"role": "user", "content": "先前问题"},
            {"role": "assistant", "content": "先前回答"},
            {"role": "user", "content": "继续"},
        ])

    async def test_first_clause_preserves_decimals_and_later_sentence_boundaries(self):
        pieces = ["今天10：", "30的价格是3.", "14元一份，", "再给出两步，分别说明。", "好。"]

        async def respond(request):
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            for piece in pieces:
                await send_chunk(response, piece)
            await response.write(b"data: [DONE]\n\n")
            return response

        dialogue = await self.adapter(respond)
        dialogue.early_clause = True
        phrases = [part async for part in dialogue.reply("价格", ())]
        self.assertEqual(phrases, ["今天10：30的价格是3.14元一份，", "再给出两步，分别说明。", "好。"])

    async def test_interruption_closes_upstream_while_tts_is_waiting(self):
        speaking = asyncio.Event()
        disconnected = asyncio.Event()

        async def respond(request):
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await send_chunk(response, "这是已经开始朗读的回答。")
            try:
                await asyncio.Future()
            finally:
                disconnected.set()

        class WaitingSpeech:
            async def synthesize(self, text):
                speaking.set()
                await asyncio.Future()
                yield b"\0\0"

        async def send(event):
            pass

        dialogue = await self.adapter(respond)
        session = Session(dialogue, WaitingSpeech(), FixtureAvatar(), send)
        self.addAsyncCleanup(session.close)
        session.start(1, "你好")
        await asyncio.wait_for(speaking.wait(), 2)
        session.interrupt(1)
        await asyncio.wait_for(disconnected.wait(), 2)
        self.assertEqual(session.history, [])

    async def test_websocket_recovers_after_upstream_disconnect(self):
        calls = 0

        async def respond(request):
            nonlocal calls
            calls += 1
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            if calls == 1:
                await send_chunk(response, "未完成的回答")
                request.transport.close()
            else:
                await send_chunk(response, "8", "stop")
                await response.write(b"data: [DONE]\n\n")
            return response

        class TestSpeech:
            async def synthesize(self, text):
                yield b"\0\0"

        url = await self.upstream(respond)
        recognizer = Mock()
        detector_factory = Mock()
        app = create_app(recognizer, detector_factory, llm_url=url,
                         avatar_url=url.split("/v1/")[0],
                         tts_url="unused", tts_model="test-model", tts_voice="test-voice")
        with patch("avatarrt.__main__.HTTPSpeech", return_value=TestSpeech()):
            async with TestClient(TestServer(app)) as browser:
                async with browser.ws_connect("/ws") as socket:
                    await socket.send_json({"type": "voice_start", "capture": 1})
                    state = await socket.receive_json(timeout=2)
                    self.assertEqual((state["type"], state["state"], state["capture"]),
                                     ("voice", "listening", 1))
                    await socket.send_json({"type": "ask", "turn": 1, "text": "你好"})
                    error = await socket.receive_json(timeout=2)
                    self.assertEqual((error["type"], error["turn"]), ("error", 1))
                    self.assertIn("对话服务", error["text"])
                    await socket.send_json({"type": "ask", "turn": 2, "text": "3加5"})
                    events = [await socket.receive_json(timeout=2) for _ in range(3)]
                    self.assertEqual([event["type"] for event in events], ["text", "media", "end"])
                    self.assertEqual(events[0]["text"], "8")
        detector_factory.assert_called_once_with()
        recognizer.close.assert_called_once_with()
