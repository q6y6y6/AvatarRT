"""One session per connection. The client acknowledges completed playback."""
import asyncio
import base64
import logging
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager

from .adapters.contracts import RATE, Avatar, Dialogue, Speech

logger = logging.getLogger(__name__)
CLOSE_TIMEOUT = 1.0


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

    def start(self, turn: int, question: str):
        if self.closed:
            raise RuntimeError("会话已关闭")
        if turn <= self.last_turn or not question.strip():
            raise ValueError("问题为空或轮次已过期")
        if self.active is not None:
            self.interrupt(self.active)
        self.active = self.last_turn = turn
        self.task = asyncio.create_task(self._answer(turn, question))
        self.tasks.add(self.task)
        self.task.add_done_callback(self.tasks.discard)

    def played(self, turn: int):
        if turn == self.active and self.pending is not None:
            self.history.append(self.pending)
            self.history = self.history[-8:]
            self.active = self.pending = self.task = None

    async def close(self):
        self.closed = True
        if self.active is not None:
            self.interrupt(self.active)
        if self.tasks:
            # Waiting with a timeout must not depend on the adapter accepting cancellation.
            _, pending = await asyncio.wait(self.tasks, timeout=CLOSE_TIMEOUT)
            if pending:
                logger.warning("%d turn task(s) still stopping after session close", len(pending))

    async def _answer(self, turn, question):
        answer = []
        offset = 0
        try:
            async with closing_stream(self.dialogue.reply(question, tuple(self.history))) as phrases:
                async for phrase in phrases:
                    if self.active != turn:
                        return
                    answer.append(phrase)
                    await self._emit(dict(type="text", turn=turn, text=phrase))
                    async with closing_stream(self.speech.synthesize(phrase)) as samples:
                        async for pcm in samples:
                            if self.active != turn:
                                return
                            if not pcm or len(pcm) % 2:
                                raise ValueError("PCM 块必须包含完整的 16 位样本")
                            await self._emit(dict(type="media", turn=turn, offset=offset, rate=RATE,
                                                 pcm=base64.b64encode(pcm).decode(),
                                                 mouth=self.avatar.mouth(pcm)))
                            offset += len(pcm) // 2
            if self.active == turn:
                self.pending = question, "".join(answer)
                await self._emit(dict(type="end", turn=turn))
        except Exception as exc:
            if self.active == turn:
                self.active = self.pending = None
                await self._emit(dict(type="error", turn=turn, text=str(exc) or type(exc).__name__))
