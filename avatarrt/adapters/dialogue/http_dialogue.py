"""Streaming HTTP dialogue for a model server."""
import json
import re
from collections.abc import AsyncIterator

import aiohttp

from ..contracts import History

SYSTEM_PROMPT = "你是实时语音对话助手。用简洁自然的中文直接回答，默认一到三句。只输出适合朗读的正文。"
SENTENCE_END = re.compile(r"[。！？!?；;\n]")
CLAUSE_END = re.compile("，")
MAX_PHRASE_LENGTH = 80


async def sse_events(content) -> AsyncIterator[str]:
    data_lines = []
    async for raw in content:
        line = raw.decode("utf-8").rstrip("\r\n")
        if line.startswith("data:"):
            data_lines.append(line[5:].removeprefix(" "))
        elif not line and data_lines:
            yield "\n".join(data_lines)
            data_lines.clear()


class HTTPDialogue:
    def __init__(self, client: aiohttp.ClientSession, url: str, model: str, *, early_clause=False):
        self.client = client
        self.url = url
        self.model = model
        self.early_clause = early_clause

    async def reply(self, question: str, history: History) -> AsyncIterator[str]:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for previous_question, previous_answer in history:
            messages.append({"role": "user", "content": previous_question})
            messages.append({"role": "assistant", "content": previous_answer})
        messages.append({"role": "user", "content": question})
        request = {
            "model": self.model, "messages": messages, "stream": True,
            "max_tokens": 160, "temperature": 0.3,
        }
        buffered = ""
        finished = spoken = False
        try:
            async with self.client.post(self.url, json=request, allow_redirects=False) as response:
                if response.status != 200:
                    raise RuntimeError(f"对话服务返回 HTTP {response.status}")
                if response.content_type != "text/event-stream":
                    raise RuntimeError("对话服务未返回流式响应")
                async for event in sse_events(response.content):
                    if event == "[DONE]":
                        finished = True
                        break
                    packet = json.loads(event)
                    if packet.get("error"):
                        raise RuntimeError("对话服务报告生成失败")
                    choices = packet.get("choices")
                    if not choices:
                        continue
                    choice = choices[0]
                    buffered += choice.get("delta", {}).get("content") or ""
                    if choice.get("finish_reason") is not None:
                        finished = True
                    while buffered:
                        stop = SENTENCE_END.search(buffered, 7, MAX_PHRASE_LENGTH)
                        if self.early_clause and not spoken:
                            clause = CLAUSE_END.search(buffered, 7, stop.start() if stop else MAX_PHRASE_LENGTH)
                            stop = clause or stop
                        if not stop and len(buffered) < MAX_PHRASE_LENGTH:
                            break
                        boundary = stop.end() if stop else MAX_PHRASE_LENGTH
                        phrase, buffered = buffered[:boundary], buffered[boundary:]
                        if phrase.strip():
                            spoken = True
                            yield phrase
        except TimeoutError as exc:
            raise RuntimeError("对话服务响应超时，请重试") from exc
        except aiohttp.ClientError as exc:
            raise RuntimeError("对话服务连接中断或不可用，请重试") from exc
        except (ValueError, AttributeError, IndexError, KeyError, TypeError) as exc:
            raise RuntimeError("对话服务返回了无效的流式数据") from exc

        if not finished:
            raise RuntimeError("对话服务提前结束，请重试")
        if buffered.strip():
            yield buffered
        elif not spoken:
            raise RuntimeError("对话服务未生成回答，请重试")
