"""Fixed and echo dialogue implementations for local demos."""
from collections.abc import AsyncIterator

from ..contracts import History


class Scripted:
    async def reply(self, question: str, history: History) -> AsyncIterator[str]:
        yield "你好，我是 Avatar RT。"
        yield "你可以在我说话时打断我，也可以直接提出下一个问题。"


class Echo:
    async def reply(self, question: str, history: History) -> AsyncIterator[str]:
        yield f"你说的是，{question}"
        if history:
            yield f"上次你说的是，{history[-1][0]}"
