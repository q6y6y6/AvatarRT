import asyncio
import base64
import unittest
from unittest.mock import patch

from avatar_fixture import FRAME_BYTES, JPEG, FixtureAvatar

from avatarrt.session import Session, trim_quiet_opening


class FixtureDialogue:
    async def reply(self, question, history):
        yield f"你说的是，{question}"


class FixtureSpeech:
    async def synthesize(self, text):
        yield b"\x00\x40" * (FRAME_BYTES // 2)
        yield b"\x00\x00" * 32


class SessionTests(unittest.IsolatedAsyncioTestCase):
    def setup_session(self, dialogue=None, speech=None, avatar=None, **options):
        self.events = []

        async def send(event):
            self.events.append(event)

        self.session = Session(dialogue or FixtureDialogue(), speech or FixtureSpeech(),
                               avatar or FixtureAvatar(), send, **options)
        self.addAsyncCleanup(self.session.close)
        return self.session

    def test_trim_only_confirmed_quiet_preserves_a_frame_before_onset(self):
        quiet = b"\x10\x00" * (FRAME_BYTES // 2)
        signal = b"\x00\x80" * (FRAME_BYTES // 2)
        for clip in (quiet * 9, signal * 6, quiet + signal, quiet * 8 + signal,
                     b"\xef\xff" + quiet * 5 + signal, quiet * 5 + b"\x80\x00"):
            self.assertEqual(trim_quiet_opening(clip), clip)
        self.assertEqual(trim_quiet_opening(quiet * 4 + signal), quiet + signal)
        self.assertEqual(trim_quiet_opening(quiet * 6 + signal), quiet * 3 + signal)

    async def test_optional_preroll_is_independent_of_chunking_and_only_shortens_the_first_phrase(self):
        class Dialogue:
            async def reply(self, question, history):
                yield "第一句。"
                yield "第二句。"

        quiet = bytes(FRAME_BYTES)
        signal = b"\x00\x80" * (FRAME_BYTES // 2)

        class Speech:
            def __init__(self, pcm, chunk):
                self.pcm = pcm
                self.chunk = chunk

            async def synthesize(self, text):
                for pos in range(0, len(self.pcm), self.chunk):
                    yield self.pcm[pos:pos + self.chunk]

        for enabled, chunk, size in ((True, 212, 5), (True, 4096, 1), (False, 100000, 7), (True, 100000, 7)):
            original = quiet * 5 + signal * size
            session = self.setup_session(Dialogue(), Speech(original, chunk), trim_opening=enabled)
            session.start(1, "提问")
            await session.task
            media = [e for e in self.events if e["type"] == "media"]
            audio = b"".join(base64.b64decode(e["pcm"]) for e in media)
            expected = original[3 * FRAME_BYTES:] if enabled else original
            self.assertEqual(audio, expected + original)
            self.assertEqual([e["offset"] for e in media], [i * FRAME_BYTES // 2 for i in range(len(media))])

    async def test_audible_opening_is_forwarded_before_requesting_the_next_chunk(self):
        first = bytes(3 * FRAME_BYTES) + b"\x00\x80" * FRAME_BYTES
        observed = []

        class Speech:
            async def synthesize(self, text):
                yield first
                observed.append("next")
                yield bytes(FRAME_BYTES)

        class Renderer:
            async def render_stream(self, blocks, phase):
                async for block in blocks:
                    observed.append(block)
                    for offset in range(0, len(block), FRAME_BYTES):
                        yield block[offset:offset + FRAME_BYTES], JPEG

        session = self.setup_session(speech=Speech(), avatar=Renderer(), trim_opening=True)
        session.start(1, "接着说")
        await session.task
        self.assertEqual(observed, [first[2 * FRAME_BYTES:], "next", bytes(FRAME_BYTES)])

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
        stats = session.metrics
        self.assertEqual((stats.turns, stats.completed, stats.interruptions, stats.active_turns), (2, 1, 1, 0))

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
        stats = session.metrics
        self.assertEqual((stats.turns, stats.abandoned_turns, stats.failed_turns, stats.active_turns), (1, 1, 0, 0))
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
        self.assertEqual((session.metrics.abandoned_turns, session.metrics.active_turns), (1, 0))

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

    async def test_binary_media_keeps_control_messages_and_sample_offsets(self):
        events = []

        async def send(event):
            events.append(event)

        session = Session(FixtureDialogue(), FixtureSpeech(), FixtureAvatar(), send, binary_media=True)
        self.addAsyncCleanup(session.close)
        turn = 0xF1020304
        with patch("avatarrt.session.monotonic", return_value=1.0):
            session.start(turn, "你好", start_frame=2**32 - 1)
            await session.task
        self.assertEqual(events, [
            {"type": "text", "turn": turn, "text": "你说的是，你好"},
            bytes.fromhex("f1020304 00000000 ffffffff 000006e4") + b"\x00\x40" * 882 + JPEG,
            bytes.fromhex("f1020304 00000372 00000000 00000040") + bytes(64) + JPEG,
            {"type": "end", "turn": turn},
        ])
        session.played(turn)
        self.assertEqual(session.history, [("你好", "你说的是，你好")])

    async def test_stalled_playback_releases_renderer_then_next_turn_can_complete(self):
        closed = asyncio.Event()

        class Speech:
            async def synthesize(self, text):
                yield bytes(FRAME_BYTES * (26 if "卡住" in text else 1))

        class Avatar:
            async def render(self, pcm, start_frame):
                try:
                    for _ in range(0, len(pcm), FRAME_BYTES):
                        yield JPEG
                finally:
                    closed.set()

        session = self.setup_session(speech=Speech(), avatar=Avatar())
        with patch("avatarrt.session.PLAYBACK_TIMEOUT", 0.02):
            session.start(1, "卡住")
            await asyncio.sleep(0)
            session.media_progress(1, 1)
            await asyncio.wait_for(session.task, 1)
        self.assertTrue(closed.is_set())
        self.assertEqual(self.events[-1]["type"], "error")
        self.assertIn("播放超时", self.events[-1]["text"])
        self.assertEqual((session.metrics.failed_turns, session.metrics.abandoned_turns), (1, 0))
        self.assertIsNone(session.active)
        session.played(1)
        session.start(2, "恢复")
        await session.task
        session.played(2)
        self.assertEqual(session.history, [("恢复", "你说的是，恢复")])

    async def test_binary_transport_timeout_is_cancelled_without_sending_more(self):
        events = []

        async def send(event):
            events.append(event)
            if isinstance(event, bytes):
                raise TimeoutError

        session = Session(FixtureDialogue(), FixtureSpeech(), FixtureAvatar(), send, binary_media=True)
        self.addAsyncCleanup(session.close)
        session.start(1, "你好")
        with self.assertRaises(asyncio.CancelledError):
            await session.task
        self.assertIsNone(session.active)
        self.assertFalse(session.history)
        self.assertEqual(len(events), 2)
        self.assertEqual((session.metrics.abandoned_turns, session.metrics.active_turns), (1, 0))

    async def test_model_failure_is_only_counted_once_when_the_error_notification_also_fails(self):
        class BrokenDialogue:
            async def reply(self, question, history):
                yield "开场"
                raise ConnectionResetError("上游连接中断")

        async def send(event):
            if event["type"] == "error":
                raise BrokenPipeError

        session = Session(BrokenDialogue(), FixtureSpeech(), FixtureAvatar(), send)
        with self.assertLogs("avatarrt.session", "WARNING"):
            session.start(1, "你好")
            with self.assertRaises(asyncio.CancelledError):
                await session.task
        session.played(1)
        session.interrupt(1)
        await session.close()
        stats = session.metrics
        self.assertEqual((stats.turns, stats.failed_turns, stats.abandoned_turns, stats.active_turns), (1, 1, 0, 0))

    async def test_unknown_adapter_failures_keep_private_details_out_of_messages_and_logs(self):
        class FaultyAdapter:
            async def reply(self, question, history):
                yield "第一句"
                raise RuntimeError("private-service-url?key=sensitive")

        session = self.setup_session(dialogue=FaultyAdapter())
        with self.assertLogs("avatarrt.session", "WARNING") as log:
            session.start(1, "秘密问题")
            await session.task
        self.assertEqual([e["type"] for e in self.events], ["text", "media", "media", "error"])
        self.assertIn("重试", self.events[-1]["text"])
        self.assertFalse(session.history)
        self.assertIn("RuntimeError", log.output[0])
        self.assertIn("reply", log.output[0])
        for private in ("private-service-url", "sensitive", "秘密问题"):
            self.assertNotIn(private, str(self.events) + str(log.output))
