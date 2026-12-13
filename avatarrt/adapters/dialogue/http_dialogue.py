"""Streaming HTTP dialogue for a model server."""
import json
import re
from collections.abc import AsyncIterator
from unicodedata import category

import aiohttp

from . import MAX_CHAT_REQUEST_BYTES
from ..contracts import History, ServiceError

SYSTEM_PROMPT = "你是实时语音对话助手。用简洁自然的中文直接回答，默认一到三句。只输出适合朗读的正文。"
SENTENCE_END = re.compile(r"[。！？!?；;\n]")
CLAUSE_END = re.compile("，")
CLOSING_MARKS = '。！？!?；;…”’」』）】》〉")]'
MAX_PHRASE_LENGTH = 80
MAX_ANSWER_CHARS = 2048
MAX_SSE_EVENT_BYTES = 128 * 1024
MAX_SSE_BYTES = 1024 * 1024
MAX_SSE_LINES = 2048
ANSWER_TOO_LONG = "回答过长，未能完整生成，请简短提问或分步重试。"


def _has_spoken_text(text):
    return any(not char.isspace() and not category(char).startswith("P") for char in text)


async def sse_events(content) -> AsyncIterator[str]:
    data_lines = []
    size = total = lines = 0
    async for raw in content:
        # Count even heartbeats, blank lines and metadata with no choices.
        total += len(raw)
        lines += 1
        if total > MAX_SSE_BYTES or lines > MAX_SSE_LINES:
            raise ServiceError("对话服务返回过多流式数据，请重试。")
        line = raw.decode("utf-8").rstrip("\r\n")
        if line.startswith("data:"):
            size += len(raw)
            if size > MAX_SSE_EVENT_BYTES:
                raise ServiceError("对话服务返回的单个事件过大")
            data_lines.append(line[5:].removeprefix(" "))
        elif not line and data_lines:
            yield "\n".join(data_lines)
            data_lines.clear()
            size = 0


class HTTPDialogue:
    def __init__(self, client: aiohttp.ClientSession, url: str, model: str, *, early_clause=False,
                 system_prompt=SYSTEM_PROMPT, headers=None):
        self.client = client
        self.url = url
        self.model = model
        self.early_clause = early_clause
        self.system_prompt = system_prompt
        self.headers = headers

    def _request_payload(self, question: str, history: History):
        messages = [{"role": "system", "content": self.system_prompt}]
        for previous_question, previous_answer in history:
            messages.append({"role": "user", "content": previous_question})
            messages.append({"role": "assistant", "content": previous_answer})
        messages.append({"role": "user", "content": question})
        request = {
            "model": self.model, "messages": messages, "stream": True,
            "max_tokens": 160, "temperature": 0.3,
        }
        # Keep the prompt and current question. Evict only whole pairs from this request.
        while True:
            body = json.dumps(request, ensure_ascii=False, separators=(",", ":")).encode()
            if len(body) <= MAX_CHAT_REQUEST_BYTES:
                return aiohttp.BytesPayload(body, content_type="application/json")
            if len(messages) == 2:
                raise ServiceError("对话请求过长，请缩短问题或检查角色设置。")
            del messages[1:3]

    async def reply(self, question: str, history: History) -> AsyncIterator[str]:
        payload = self._request_payload(question, history)
        buffered = ""
        answer_chars = 0
        finished = spoken = False
        try:
            async with self.client.post(self.url, data=payload, headers=self.headers, allow_redirects=False) as response:
                if response.status != 200:
                    raise ServiceError(f"对话服务返回 HTTP {response.status}")
                if response.content_type != "text/event-stream":
                    raise ServiceError("对话服务未返回流式响应")
                async for event in sse_events(response.content):
                    if event == "[DONE]":
                        finished = True
                        break
                    packet = json.loads(event)
                    if packet.get("error"):
                        raise ServiceError("对话服务报告生成失败")
                    choices = packet.get("choices")
                    if not choices:
                        continue
                    choice = choices[0]
                    reason = choice.get("finish_reason")
                    if reason == "length":
                        raise ServiceError(ANSWER_TOO_LONG)
                    if reason not in (None, "", "stop"):
                        raise ServiceError("对话服务未能完成回答，请换个说法重试。")
                    finished = reason == "stop"
                    text = choice.get("delta", {}).get("content") or ""
                    answer_chars += len(text)
                    if answer_chars > MAX_ANSWER_CHARS:
                        raise ServiceError(ANSWER_TOO_LONG)
                    buffered += text
                    if finished:
                        # Yielding a sentence can suspend us for the duration of its synthesis and playback.
                        response.release()
                    while buffered:
                        stop = SENTENCE_END.search(buffered, 7, MAX_PHRASE_LENGTH)
                        if self.early_clause and not spoken:
                            clause = CLAUSE_END.search(buffered, 7, stop.start() if stop else MAX_PHRASE_LENGTH)
                            stop = clause or stop
                        if not stop and len(buffered) < MAX_PHRASE_LENGTH:
                            break
                        boundary = stop.end() if stop else MAX_PHRASE_LENGTH
                        # Include adjacent punctuation already available without waiting for another token.
                        while boundary < min(MAX_PHRASE_LENGTH, len(buffered)) and buffered[boundary] in CLOSING_MARKS:
                            boundary += 1
                        phrase, buffered = buffered[:boundary], buffered[boundary:]
                        if _has_spoken_text(phrase):
                            spoken = True
                            yield phrase
                    if finished:
                        break
        except TimeoutError as exc:
            raise ServiceError("对话服务响应超时，请重试") from exc
        except aiohttp.ClientError as exc:
            raise ServiceError("对话服务连接中断或不可用，请重试") from exc
        except (ValueError, AttributeError, IndexError, KeyError, TypeError) as exc:
            raise ServiceError("对话服务返回了无效的流式数据") from exc

        if not finished:
            raise ServiceError("对话服务提前结束，请重试")
        if _has_spoken_text(buffered):
            yield buffered
        elif not spoken:
            raise ServiceError("对话服务未生成回答，请重试")
