import asyncio
import json
from unittest.mock import AsyncMock, Mock, patch

from aiohttp import ClientSession, web
from aiohttp.test_utils import TestClient, TestServer

from avatar_fixture import FixtureAvatar, render_avatar
from voice_fixture import Detector, VoiceGatewayTestCase
from avatarrt.__main__ import create_app
from avatarrt.adapters.contracts import ServiceError
from avatarrt.adapters.dialogue.http_dialogue import HTTPDialogue
from avatarrt.session import Session


async def send_chunk(response, text, finish=None):
    data = {"choices": [{"delta": {"content": text}, "finish_reason": finish}]}
    await response.write(f"data: {json.dumps(data, ensure_ascii=False)}\n\n".encode())


class HTTPDialogueTests(VoiceGatewayTestCase):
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

    async def test_long_context_uses_utf8_and_keeps_the_newest_complete_pairs(self):
        seen = []

        async def respond(request):
            body = await request.read()
            seen.append((request.content_type, body))
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await send_chunk(response, "好", "stop")
            return response

        dialogue = await self.adapter(respond)
        dialogue.system_prompt = "🎤" * 4096
        question = "问" * 300
        for answer, kept in (("答" * 100, 8), ("🎤" * 2048, 5)):
            history = tuple((str(n) + "问" * 299, answer) for n in range(8))
            self.assertEqual([p async for p in dialogue.reply(question, history)], ["好"])
            content_type, body = seen[-1]
            self.assertEqual(content_type, "application/json")
            self.assertLessEqual(len(body), 64 * 1024)
            expected = [{"role": "system", "content": dialogue.system_prompt}]
            for previous, reply in history[-kept:]:
                expected.extend([{"role": "user", "content": previous}, {"role": "assistant", "content": reply}])
            expected.append({"role": "user", "content": question})
            self.assertEqual(json.loads(body)["messages"], expected)

        dialogue.system_prompt = "问" * (64 * 1024)
        with self.assertRaisesRegex(ServiceError, "请求过长"):
            await anext(dialogue.reply(question, ()))
        self.assertEqual(len(seen), 2)

    async def test_reply_limit_is_cumulative_and_rejects_excess_before_synthesis(self):
        async def respond(request):
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await send_chunk(response, "甲" * 1024)
            await send_chunk(response, "乙" * 1024 + extra, "stop")
            return response

        dialogue = await self.adapter(respond)
        extra = ""
        self.assertEqual("".join([p async for p in dialogue.reply("问题", ())]), "甲" * 1024 + "乙" * 1024)
        extra = "丙"
        phrases = []
        with self.assertRaisesRegex(ServiceError, "回答过长"):
            async for phrase in dialogue.reply("问题", ()):
                phrases.append(phrase)
        self.assertTrue(phrases)
        self.assertNotIn("乙", "".join(phrases))

    async def test_heartbeats_and_empty_events_are_bounded_before_eof(self):
        async def respond(request):
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await response.write(payload)
            await asyncio.Future()

        dialogue = await self.adapter(respond)
        for payload in (b"data: {}\n\n" * 1025, (b":" + b"x" * 8192 + b"\n") * 128):
            with self.subTest(size=len(payload)):
                async with asyncio.timeout(2):
                    with self.assertRaisesRegex(ServiceError, "过多"):
                        await anext(dialogue.reply("问题", ()))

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
        recognizer = Mock(transcribe=AsyncMock(side_effect=["你好", "3加5"]))
        detector_factory = Mock(side_effect=Detector)
        app = create_app(recognizer, detector_factory, llm_url=url,
                         avatar_url=url.split("/v1/")[0],
                         tts_url="unused", tts_model="test-model", tts_voice="test-voice")
        with patch("avatarrt.__main__.HTTPSpeech", return_value=TestSpeech()):
            async with TestClient(TestServer(app)) as browser:
                async with browser.ws_connect("/ws") as socket:
                    await self.start_microphone(socket)
                    await self.ask_by_voice(socket, 1, "你好")
                    error = await socket.receive_json(timeout=2)
                    self.assertEqual((error["type"], error["turn"]), ("error", 1))
                    self.assertIn("对话服务", error["text"])
                    await self.ask_by_voice(socket, 2, "3加5")
                    events = [await socket.receive_json(timeout=2) for _ in range(3)]
                    self.assertEqual([event["type"] for event in events], ["text", "media", "end"])
                    self.assertEqual(events[0]["text"], "8")
        detector_factory.assert_called_once_with()
        self.assertEqual(recognizer.transcribe.await_count, 2)
        recognizer.close.assert_called_once_with()

    async def test_finished_short_answer_does_not_wait_for_done_or_socket_close(self):
        disconnected = asyncio.Event()

        async def respond(request):
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await send_chunk(response, "等于", "")
            await send_chunk(response, "八。", "stop")
            try:
                await asyncio.Future()
            finally:
                disconnected.set()

        dialogue = await self.adapter(respond)
        async with asyncio.timeout(1):
            self.assertEqual([text async for text in dialogue.reply("三加五？", ())], ["等于八。"])
            await disconnected.wait()

    async def test_multiline_sse_size_limit_applies_before_event_completion(self):
        async def respond(request):
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await response.write((b"data: " + b"x" * 8192 + b"\n") * 17)
            await asyncio.Future()

        dialogue = await self.adapter(respond)
        async with asyncio.timeout(1):
            with self.assertRaisesRegex(RuntimeError, "事件过大"):
                await anext(dialogue.reply("你好", ()))

    async def test_non_stop_finish_rejects_the_final_packet_even_if_it_contains_a_sentence(self):
        async def respond(request):
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await send_chunk(response, "这句话不能作为正式回答。", reason)
            await response.write(b"data: [DONE]\n\n")
            return response

        dialogue = await self.adapter(respond)
        for reason in ("length", "content_filter", "tool_calls", "error", "private-reason", False):
            with self.subTest(reason=reason):
                with self.assertRaises(ServiceError) as error:
                    await anext(dialogue.reply("提问", ()))
                self.assertNotIn("private-reason", str(error.exception))

    async def test_length_stop_after_one_spoken_sentence_leaves_no_history(self):
        requests = []
        phrases = []
        events = []

        async def respond(request):
            requests.append((await request.json())["messages"])
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            if len(requests) == 1:
                await send_chunk(response, "这是可以完整朗读的第一句。还有一段")
                await send_chunk(response, "", "length")
            else:
                await send_chunk(response, "8")
            await response.write(b"data: [DONE]\n\n")
            return response

        class Speech:
            async def synthesize(self, text):
                phrases.append(text)
                yield bytes(32)

        async def send(event):
            events.append(event)

        session = Session(await self.adapter(respond), Speech(), FixtureAvatar(), send)
        self.addAsyncCleanup(session.close)
        with self.assertLogs("avatarrt.session", "WARNING"):
            session.start(1, "第一问")
            await session.task
        session.played(1)
        self.assertEqual([e["type"] for e in events], ["text", "media", "error"])
        self.assertIn("过长", events[-1]["text"])
        self.assertIn("简短", events[-1]["text"])
        self.assertEqual(session.metrics.failed_turns, 1)
        session.start(2, "第二问")
        await session.task
        session.played(2)
        self.assertEqual(phrases, ["这是可以完整朗读的第一句。", "8"])
        self.assertEqual(requests[-1][1:], [{"role": "user", "content": "第二问"}])
        self.assertEqual(session.history, [("第二问", "8")])

    async def test_closing_marks_join_the_current_packet_without_waiting_for_a_later_one(self):
        release = asyncio.Event()

        async def respond(request):
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await send_chunk(response, "他问我“明天还会下雨吗？！”")
            await release.wait()
            await send_chunk(response, "……")
            await response.write(b"data: [DONE]\n\n")
            return response

        dialogue = await self.adapter(respond)
        reply = dialogue.reply("提问", ())
        try:
            self.assertEqual(await asyncio.wait_for(anext(reply), 1), "他问我“明天还会下雨吗？！”")
        finally:
            release.set()
        self.assertIsNone(await anext(reply, None))

    async def test_punctuation_only_is_not_speech_but_short_words_and_numbers_are(self):
        async def respond(request):
            answer = (await request.json())["messages"][-1]["content"]
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            await send_chunk(response, answer, "stop")
            return response

        dialogue = await self.adapter(respond)
        for text in ("8", "OK", "嗯", "3.14", "C++"):
            self.assertEqual([p async for p in dialogue.reply(text, ())], [text])
        with self.assertRaisesRegex(ServiceError, "未生成"):
            await anext(dialogue.reply("……。！？”   ", ()))

    async def test_terminal_packet_releases_chat_slot_before_its_first_sentence_is_played(self):
        slot = asyncio.Lock()
        first, tail = "这是可以立即朗读的第一句。", "还有一句。"

        async def respond(request):
            question = (await request.json())["messages"][-1]["content"]
            async with slot:
                response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
                await response.prepare(request)
                if question == "甲":
                    await send_chunk(response, first + tail, "stop")
                    await asyncio.Future()  # The provider delays EOF after the final choice.
                await send_chunk(response, "8", "stop")
                return response

        dialogue = await self.adapter(respond)
        playing = dialogue.reply("甲", ())
        self.addAsyncCleanup(playing.aclose)
        self.assertEqual(await anext(playing), first)
        async with asyncio.timeout(1):
            self.assertEqual([p async for p in dialogue.reply("乙", ())], ["8"])
        self.assertEqual([p async for p in playing], [tail])
