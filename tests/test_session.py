import asyncio
import base64
import unittest
from unittest.mock import patch

from avatar_fixture import FRAME_BYTES, JPEG, FixtureAvatar

from avatarrt.session import Session


class FixtureDialogue:
    async def reply(self, question, history):
        yield f"你说的是，{question}"


class FixtureSpeech:
    async def synthesize(self, text):
        yield b"\x00\x40" * (FRAME_BYTES // 2)
        yield b"\x00\x00" * 32


class SessionTests(unittest.IsolatedAsyncioTestCase):
    def setup_session(self, dialogue=None, speech=None, avatar=None):
        self.events = []

        async def send(event):
            self.events.append(event)

        self.session = Session(dialogue or FixtureDialogue(), speech or FixtureSpeech(),
                               avatar or FixtureAvatar(), send)
        self.addAsyncCleanup(self.session.close)
        return self.session

    async def test_sample_clock_and_playback_ack(self):
        session = self.setup_session()
        session.start(1, "你好")
        await session.task
        media = [e for e in self.events if e["type"] == "media"]
        self.assertEqual([e["offset"] for e in media], [0, 882])
        self.assertEqual([len(base64.b64decode(e["pcm"])) for e in media], [FRAME_BYTES, 64])
        self.assertEqual([base64.b64decode(e["jpeg"]) for e in media], [JPEG, JPEG])
        self.assertEqual(session.history, [])
        session.played(1)
        session.played(1)
        self.assertEqual(session.history, [("你好", "你说的是，你好")])

    async def test_late_audio_after_interruption(self):
        entered = asyncio.Event()
        release = asyncio.Event()

        class LateSpeech(FixtureSpeech):
            async def synthesize(self, text):
                if "旧问题" in text:
                    yield b"\x00\x20"
                    entered.set()
                    try:
                        await release.wait()
                    except asyncio.CancelledError:
                        await release.wait()
                    yield b"\x00\x30"
                else:
                    yield b"\x00\x40"

        session = self.setup_session(speech=LateSpeech())
        session.start(1, "旧问题")
        old_task = session.task
        await asyncio.wait_for(entered.wait(), 1)
        count = len(self.events)
        session.start(2, "新问题")
        session.interrupt(1)
        session.played(1)
        release.set()
        await asyncio.gather(old_task, session.task)
        self.assertTrue(all(e["turn"] == 2 for e in self.events[count:]))
        session.played(2)
        self.assertEqual(session.history, [("新问题", "你说的是，新问题")])

    async def test_late_video_after_interruption_and_batch_recovery(self):
        entered, release = asyncio.Event(), asyncio.Event()

        class DelayedAvatar(FixtureAvatar):
            async def render(self, pcm, start_frame):
                if not entered.is_set():
                    yield JPEG
                    entered.set()
                    try:
                        await release.wait()
                    except asyncio.CancelledError:
                        await release.wait()
                    yield JPEG
                else:
                    async for frame in super().render(pcm, start_frame):
                        yield frame

        session = self.setup_session(avatar=DelayedAvatar())
        session.start(1, "旧问题")
        old = session.task
        try:
            await asyncio.wait_for(entered.wait(), 1)
            session.start(2, "新问题")
            release.set()
            await asyncio.gather(old, session.task)
            self.assertEqual([e["turn"] for e in self.events if e["type"] == "media"], [1, 2, 2])
            self.assertEqual(self.events[-1]["type"], "end")
        finally:
            release.set()

    async def test_short_video_fails_the_turn(self):
        class ShortAvatar:
            async def render(self, pcm, start_frame):
                yield JPEG

        session = self.setup_session(avatar=ShortAvatar())
        session.start(1, "你好")
        await session.task
        self.assertEqual([e["type"] for e in self.events], ["text", "media", "error"])
        self.assertIn("提前结束", self.events[-1]["text"])
        self.assertEqual(session.history, [])

    async def test_source_frame_cursor_continues_across_phrases(self):
        offsets = []

        class TwoPhrases:
            async def reply(self, question, history):
                yield "第一句。"
                yield "第二句。"

        class RecordingAvatar(FixtureAvatar):
            async def render(self, pcm, start_frame):
                offsets.append(start_frame)
                async for frame in super().render(pcm, start_frame):
                    yield frame

        session = self.setup_session(TwoPhrases(), avatar=RecordingAvatar())
        with patch("avatarrt.session.monotonic", side_effect=[10.0, 11.0]):
            session.start(1, "你好", start_frame=17)
            await session.task
        self.assertEqual(offsets, [42, 44])
        self.assertEqual([e["source_frame"] for e in self.events if e["type"] == "media"],
                         [42, 43, 44, 45])
        self.assertEqual([e["offset"] for e in self.events if e["type"] == "media"],
                         [0, 882, 914, 1796])

    async def test_media_waits_for_browser_playback_progress(self):
        class LongSpeech:
            async def synthesize(self, text):
                yield b"\x00" * (FRAME_BYTES * 26)

        session = self.setup_session(speech=LongSpeech())
        session.start(1, "一段回答")
        await asyncio.sleep(0)
        self.assertEqual(sum(e["type"] == "media" for e in self.events), 25)
        session.media_progress(0, 882)
        session.media_progress(1, 30000)
        await asyncio.sleep(0)
        self.assertFalse(session.task.done())
        session.media_progress(1, 882)
        await asyncio.wait_for(session.task, 1)
        self.assertEqual(sum(e["type"] == "media" for e in self.events), 26)
        self.assertEqual(self.events[-1]["type"], "end")

    async def test_dialogue_replacement(self):
        class FixedDialogue:
            async def reply(self, question, history):
                yield "固定回答"

        session = self.setup_session(FixedDialogue())
        session.start(1, "示例")
        await session.task
        session.played(1)
        self.assertEqual(session.history, [("示例", "固定回答")])

    async def test_error_then_next_turn(self):
        class Flaky(FixtureSpeech):
            async def synthesize(self, text):
                if "失败" in text:
                    raise RuntimeError("失败")
                yield b"\x00\x40"

        session = self.setup_session(speech=Flaky())
        session.start(1, "失败")
        await session.task
        self.assertEqual(self.events[-1]["type"], "error")
        session.start(2, "恢复")
        await session.task
        session.played(2)
        self.assertEqual(session.history, [("恢复", "你说的是，恢复")])

    async def test_connection_lost_during_send(self):
        calls = []

        async def disconnected(event):
            calls.append(event["type"])
            raise ConnectionResetError

        session = Session(FixtureDialogue(), FixtureSpeech(), FixtureAvatar(), disconnected)
        session.start(1, "你好")
        with self.assertRaises(asyncio.CancelledError):
            await session.task
        await session.close()
        self.assertEqual(calls, ["text"])
        self.assertIsNone(session.active)
        self.assertFalse(session.history)

    async def test_close_waits_for_adapter_finalizers(self):
        sending = asyncio.Event()
        cleanup = []

        class Dialogue:
            async def reply(self, question, history):
                try:
                    yield question
                finally:
                    await asyncio.sleep(0)
                    cleanup.append("dialogue")

        class Speech:
            async def synthesize(self, text):
                try:
                    yield b"\x00\x40"
                finally:
                    await asyncio.sleep(0)
                    cleanup.append("speech")

        async def send(event):
            if event["type"] == "media":
                sending.set()
                await asyncio.Future()

        session = Session(Dialogue(), Speech(), FixtureAvatar(), send)
        self.addAsyncCleanup(session.close)
        session.start(1, "你好")
        await asyncio.wait_for(sending.wait(), 1)
        await session.close()
        self.assertEqual(cleanup, ["speech", "dialogue"])

    async def test_close_is_bounded_when_cancelled_adapter_keeps_waiting(self):
        entered = asyncio.Event()
        release = asyncio.Event()

        class SlowSpeech:
            async def synthesize(self, text):
                entered.set()
                try:
                    await release.wait()
                except asyncio.CancelledError:
                    await release.wait()
                yield b"\x00\x40"

        session = self.setup_session(speech=SlowSpeech())
        session.start(1, "你好")
        task = session.task
        await asyncio.wait_for(entered.wait(), 1)
        session.interrupt(1)
        try:
            with patch("avatarrt.session.CLOSE_TIMEOUT", 0.01), self.assertLogs(
                "avatarrt.session", level="WARNING"
            ):
                await asyncio.wait_for(session.close(), 1)
            self.assertFalse(task.done())
            self.assertIsNone(session.active)
        finally:
            release.set()
            await asyncio.wait_for(task, 1)
        self.assertEqual([event["type"] for event in self.events], ["text"])
