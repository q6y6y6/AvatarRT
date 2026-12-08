"""One session per connection. The client acknowledges completed playback."""
import asyncio
import base64
import logging
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from time import monotonic

from .adapters.contracts import AVATAR_FPS, MAX_AVATAR_AUDIO_BYTES, MEDIA_FRAME_BYTES, RATE, Avatar, Dialogue, Speech

logger = logging.getLogger(__name__)
CLOSE_TIMEOUT = 1.0
MEDIA_AHEAD_SAMPLES = RATE


@asynccontextmanager
async def closing_stream(iterator):
    """Close adapters that expose aclose, including async generators."""
    try:
        yield iterator
    finally:
        close = getattr(iterator, "aclose", None)
        if close is not None:
            await close()


class Session:
    def __init__(self, dialogue: Dialogue, speech: Speech, avatar: Avatar,
                 send: Callable[[dict], Awaitable[None]]):
        self.dialogue, self.speech, self.avatar = dialogue, speech, avatar
        self._send = send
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

    async def _emit(self, event: dict):
        try:
            await self._send(event)
        except ConnectionError as exc:
            # Transport loss terminates delivery even if it races model failure.
            if self.active == event["turn"]:
                self.active = self.pending = None
            raise asyncio.CancelledError from exc

    def interrupt(self, turn: int):
        if turn != self.active:
            return
        self.active = self.pending = None
        if self.task:
            self.task.cancel()
            self.task = None

    def start(self, turn: int, question: str, *, start_frame: int | None = None):
        if self.closed:
            raise RuntimeError("会话已关闭")
        if turn <= self.last_turn or not question.strip():
            raise ValueError("问题为空或轮次已过期")
        if self.active is not None:
            self.interrupt(self.active)
        self.active = self.last_turn = turn
        self.sent_samples = self.played_samples = 0
        self.playback_progress.clear()
        self.task = asyncio.create_task(self._answer(turn, question, start_frame, monotonic()))
        self.tasks.add(self.task)
        self.task.add_done_callback(self.tasks.discard)

    def played(self, turn: int):
        if turn == self.active and self.pending is not None:
            self.history.append(self.pending)
            self.history = self.history[-8:]
            self.active = self.pending = self.task = None

    def media_progress(self, turn: int, offset: int):
        if turn == self.active and self.played_samples < offset <= self.sent_samples:
            self.played_samples = offset
            self.playback_progress.set()

    async def wait_for_media_slot(self, turn: int, end_offset: int) -> bool:
        # Keep at most one second of decoded media in flight while the browser plays.
        while self.active == turn and end_offset - self.played_samples > MEDIA_AHEAD_SAMPLES:
            self.playback_progress.clear()
            await self.playback_progress.wait()
        return self.active == turn

    async def close(self):
        self.closed = True
        if self.active is not None:
            self.interrupt(self.active)
        if self.tasks:
            # Waiting with a timeout must not depend on the adapter accepting cancellation.
            _, pending = await asyncio.wait(self.tasks, timeout=CLOSE_TIMEOUT)
            if pending:
                logger.warning("%d turn task(s) still stopping after session close", len(pending))

    async def _answer(self, turn, question, start_frame, started_at):
        answer = []
        offset = 0
        frame_index = 0
        try:
            async with closing_stream(self.dialogue.reply(question, tuple(self.history))) as phrases:
                async for phrase in phrases:
                    if self.active != turn:
                        return
                    answer.append(phrase)
                    await self._emit(dict(type="text", turn=turn, text=phrase))
                    audio = bytearray()
                    async with closing_stream(self.speech.synthesize(phrase)) as samples:
                        async for pcm in samples:
                            if self.active != turn:
                                return
                            if not pcm or len(pcm) % 2:
                                raise ValueError("PCM 块必须包含完整的 16 位样本")
                            if len(audio) + len(pcm) > MAX_AVATAR_AUDIO_BYTES:
                                raise ValueError("单个合成句段超过 60 秒")
                            audio.extend(pcm)
                    if self.active != turn:
                        return
                    if not audio:
                        raise ValueError("语音合成未返回音频")
                    # The browser keeps animating while the dialogue and TTS models run.
                    if start_frame is not None:
                        frame_index = start_frame + round((monotonic() - started_at) * AVATAR_FPS)
                        start_frame = None
                    sent = 0
                    async with closing_stream(self.avatar.render(bytes(audio), frame_index)) as frames:
                        async for jpeg in frames:
                            if self.active != turn:
                                return
                            pcm = audio[sent:sent + MEDIA_FRAME_BYTES]
                            if not pcm:
                                raise ValueError("人物驱动返回了多余画面")
                            end_offset = offset + len(pcm) // 2
                            if not await self.wait_for_media_slot(turn, end_offset):
                                return
                            self.sent_samples = end_offset
                            await self._emit(dict(type="media", turn=turn, offset=offset, rate=RATE,
                                                 source_frame=frame_index,
                                                 pcm=base64.b64encode(pcm).decode(),
                                                 jpeg=base64.b64encode(jpeg).decode()))
                            offset = end_offset
                            sent += len(pcm)
                            frame_index += 1
                    if self.active == turn and sent != len(audio):
                        raise ValueError("人物驱动画面提前结束")
            if self.active == turn:
                self.pending = question, "".join(answer)
                await self._emit(dict(type="end", turn=turn))
        except Exception as exc:
            if self.active == turn:
                self.active = self.pending = None
                await self._emit(dict(type="error", turn=turn, text=str(exc) or type(exc).__name__))
