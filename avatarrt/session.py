"""One session per connection. The client acknowledges completed playback."""
import asyncio
import base64
import logging
import struct
from collections.abc import Awaitable, Callable
from contextlib import aclosing
from time import monotonic
from traceback import extract_tb

import numpy as np

from .adapters.avatar.phrase import render_phrase
from .adapters.contracts import (
    AVATAR_FPS, MAX_AVATAR_AUDIO_BYTES, MAX_PHRASE_SECONDS, MEDIA_FRAME_BYTES, RATE, Avatar, Dialogue,
    InvalidMedia, ServiceError, Speech, closing_stream,
)
from .metrics import TurnMetrics

logger = logging.getLogger(__name__)
CLOSE_TIMEOUT = 1.0
PLAYBACK_TIMEOUT = 15.0
MEDIA_AHEAD_SAMPLES = RATE
MEDIA_HEADER = struct.Struct("!IIII")
OPENING_BYTES = 8 * MEDIA_FRAME_BYTES
ONSET_LEVEL = 128


def trim_quiet_opening(pcm):
    """Remove up to three quiet 40 ms frames, retaining a full frame before the first onset."""
    samples = np.frombuffer(memoryview(pcm)[:OPENING_BYTES], dtype="<i2")
    level = np.abs(samples.astype(np.int32))
    # Leave quiet-only clips and uncertain onsets unchanged.
    if not np.any(level > ONSET_LEVEL):
        return pcm
    first = int(np.argmax(level > 16)) * 2
    frames = min(3, max(0, first // MEDIA_FRAME_BYTES - 1))
    return pcm[frames * MEDIA_FRAME_BYTES:]


class Session:
    def __init__(self, dialogue: Dialogue, speech: Speech, avatar: Avatar,
                 send: Callable[[dict | bytes], Awaitable[None]], *, binary_media=False, trim_opening=False,
                 encoder_factory=None, metrics: TurnMetrics | None = None):
        self.dialogue, self.speech, self.avatar = dialogue, speech, avatar
        self._send = send
        self.metrics = metrics if metrics is not None else TurnMetrics()
        self.binary_media = binary_media
        self.encoder_factory = encoder_factory
        self.trim_opening = trim_opening
        self.history: list[tuple[str, str]] = []
        self.last_turn = 0
        self.active = None
        self.pending = None
        self.task = None
        self.tasks = set()
        self.closed = False
        self.sent_samples = 0
        self.played_samples = 0
        self.playback_progress = asyncio.Event()

    async def _emit(self, turn: int, event: dict | bytes):
        try:
            await self._send(event)
        except OSError as exc:
            # A failed error notification must not count the same turn twice.
            if self.active == turn:
                self.active = self.pending = None
                self.metrics.abandoned_turns += 1
            raise asyncio.CancelledError from exc

    def interrupt(self, turn: int):
        if self.active is not None and turn == self.active:
            self._cancel_active()
            self.metrics.interruptions += 1

    def _cancel_active(self):
        self.active = self.pending = None
        if self.task:
            self.task.cancel()
            self.task = None

    def start(self, turn: int, question: str, *, start_frame: int | None = None, speech: Speech | None = None,
              expressions=()):
        if self.closed:
            raise RuntimeError("会话已关闭")
        if self.binary_media and not 0 < turn < 2**32:
            raise ValueError("无效轮次")
        if turn <= self.last_turn or not question.strip():
            raise ValueError("问题为空或轮次已过期")
        if self.active is not None:
            self.interrupt(self.active)
        self.active = self.last_turn = turn
        self.metrics.turns += 1
        self.sent_samples = self.played_samples = 0
        self.playback_progress.clear()
        # Capture one voice per turn. A new choice must not affect an in-flight phrase or another call.
        selected = self.speech if speech is None else speech
        self.task = asyncio.create_task(self._answer(turn, question, start_frame, monotonic(), selected, expressions))
        self.tasks.add(self.task)
        self.task.add_done_callback(self.tasks.discard)

    def played(self, turn: int):
        if turn == self.active and self.pending is not None:
            self.history.append(self.pending)
            self.history = self.history[-8:]
            self.active = self.pending = self.task = None
            self.metrics.completed += 1

    def media_progress(self, turn: int, offset: int):
        if turn == self.active and self.played_samples < offset <= self.sent_samples:
            self.played_samples = offset
            self.playback_progress.set()

    async def wait_for_media_slot(self, turn: int, end_offset: int) -> bool:
        # Keep at most one second of decoded media in flight while the browser plays.
        required = end_offset - MEDIA_AHEAD_SAMPLES
        if self.played_samples < required:
            try:
                async with asyncio.timeout(PLAYBACK_TIMEOUT):
                    while self.active == turn and self.played_samples < required:
                        self.playback_progress.clear()
                        await self.playback_progress.wait()
            except TimeoutError as exc:
                raise ServiceError("播放超时，请检查音频权限或重新连接") from exc
        return self.active == turn

    async def close(self):
        self.closed = True
        if self.active is not None:
            self._cancel_active()
            self.metrics.abandoned_turns += 1
        if self.tasks:
            # Waiting with a timeout must not depend on the adapter accepting cancellation.
            _, pending = await asyncio.wait(self.tasks, timeout=CLOSE_TIMEOUT)
            if pending:
                logger.warning("%d turn task(s) still stopping after session close", len(pending))

    async def _phrase_audio(self, phrase, turn, speech):
        size = 0
        opening = bytearray() if self.trim_opening and not self.sent_samples else None
        async with closing_stream(speech.synthesize(phrase)) as blocks:
            async for block in blocks:
                if self.active != turn:
                    raise RuntimeError("轮次已结束")
                if not block or len(block) % 2:
                    raise InvalidMedia("PCM 块必须包含完整的 16 位样本")
                size += len(block)
                if size > MAX_AVATAR_AUDIO_BYTES:
                    raise InvalidMedia(f"单个合成句段超过 {MAX_PHRASE_SECONDS} 秒")
                if opening is not None:
                    if len(opening) + len(block) < OPENING_BYTES:
                        # Once speech is audible, more input cannot change the opening cut.
                        levels = np.frombuffer(block, dtype="<i2").astype(np.int32)
                        if not np.any(np.abs(levels) > ONSET_LEVEL):
                            opening.extend(block)
                            continue
                    block = trim_quiet_opening(bytes(opening) + block)
                    opening = None
                yield block
        if opening:
            yield trim_quiet_opening(bytes(opening))
        if not size:
            raise InvalidMedia("语音合成未返回音频")

    def _media(self, turn, offset, frame_index, pcm, video):
        if self.binary_media:
            header = MEDIA_HEADER.pack(turn, offset, frame_index % 2**32, len(pcm))
            return b"".join((header, pcm, video))
        return dict(type="media", turn=turn, offset=offset, rate=RATE, source_frame=frame_index,
                    pcm=base64.b64encode(pcm).decode(), jpeg=base64.b64encode(video).decode())

    async def _answer(self, turn, question, start_frame, started_at, speech, expressions):
        answer = []
        previous = None
        offset = 0
        frame_index = 0

        def phase():
            nonlocal start_frame, frame_index
            if self.active != turn:
                raise RuntimeError("轮次已结束")
            if start_frame is not None:
                frame_index = start_frame + round((monotonic() - started_at) * AVATAR_FPS)
                start_frame = None
            return frame_index

        try:
            encode = self.encoder_factory() if self.encoder_factory is not None else None
            async with closing_stream(self.dialogue.reply(question, tuple(self.history))) as phrases:
                async for phrase in phrases:
                    if self.active != turn:
                        return
                    avatar = self.avatar
                    if expressions:
                        control = expressions[min(len(answer), len(expressions) - 1)]
                        avatar = avatar.with_expression(control, previous)
                        previous = control
                    answer.append(phrase)
                    await self._emit(turn, dict(type="text", turn=turn, text=phrase))
                    async with aclosing(self._phrase_audio(phrase, turn, speech)) as samples:
                        async with closing_stream(render_phrase(avatar, samples, phase)) as frames:
                            async for pcm, jpeg in frames:
                                end_offset = offset + len(pcm) // 2
                                if not await self.wait_for_media_slot(turn, end_offset):
                                    return
                                video = jpeg
                                if encode is not None:
                                    video = await encode(jpeg)
                                    if self.active != turn:
                                        return
                                self.sent_samples = end_offset
                                await self._emit(turn, self._media(turn, offset, frame_index, pcm, video))
                                offset = end_offset
                                frame_index += 1
            if self.active == turn:
                self.pending = question, "".join(answer)
                await self._emit(turn, dict(type="end", turn=turn))
        except Exception as exc:
            if self.active == turn:
                self.active = self.pending = None
                self.metrics.failed_turns += 1
                message = str(exc) if isinstance(exc, (ServiceError, InvalidMedia)) else "本轮生成失败，请重试或检查模型服务"
                location = extract_tb(exc.__traceback__, limit=-1)[0]
                logger.warning("Turn %d failed in %s:%d (%s): %s", turn, location.name, location.lineno,
                               type(exc.__cause__ or exc).__name__, message)
                await self._emit(turn, dict(type="error", turn=turn, text=message))
