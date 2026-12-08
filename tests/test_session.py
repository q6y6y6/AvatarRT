import asyncio
import unittest
from unittest.mock import patch

from avatarrt.adapters import EnergyMouth
from avatarrt.session import Session


class FixtureDialogue:
    async def reply(self, question, history):
        yield f"你说的是，{question}"


class FixtureSpeech:
    async def synthesize(self, text):
        yield b"\x00\x40" * 160
        yield b"\x00\x00" * 32


class SessionTests(unittest.IsolatedAsyncioTestCase):
    def setup_session(self, dialogue=None, speech=None):
        self.events = []

        async def send(event):
            self.events.append(event)

        self.session = Session(dialogue or FixtureDialogue(), speech or FixtureSpeech(), EnergyMouth(), send)
        self.addAsyncCleanup(self.session.close)
        return self.session

    async def test_sample_clock_and_playback_ack(self):
        session = self.setup_session()
        session.start(1, "你好")
        await session.task
        media = [e for e in self.events if e["type"] == "media"]
        self.assertEqual([e["offset"] for e in media], [0, 160])
        self.assertEqual([e["mouth"] for e in media], [1, 0])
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

        session = Session(FixtureDialogue(), FixtureSpeech(), EnergyMouth(), disconnected)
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

        session = Session(Dialogue(), Speech(), EnergyMouth(), send)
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
