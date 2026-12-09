"""Serve one local Qwen3 checkpoint on CUDA using the chat SSE interface."""
import argparse
import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

from aiohttp import web


class QwenDialogue:
    def __init__(self, directory):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            directory, local_files_only=True, dtype=torch.float16, device_map={"": "cuda:0"}).eval()

    def generate(self, messages, limit, temperature, emit, cancelled):
        import torch
        from transformers import StoppingCriteriaList, TextStreamer

        class Stream(TextStreamer):
            def on_finalized_text(self, text, stream_end=False):
                if text:
                    emit(text)

        with torch.inference_mode():
            prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                        enable_thinking=False)
            inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(self.model.device)
            self.model.generate(**inputs, max_new_tokens=limit, do_sample=True, temperature=temperature,
                                streamer=Stream(self.tokenizer, skip_prompt=True, skip_special_tokens=True),
                                stopping_criteria=StoppingCriteriaList([lambda *a, **kw: cancelled.is_set()]))


def create_app(model, name):
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="qwen-dialogue")

    async def chat(request):
        try:
            body = await request.json()
        except (ValueError, UnicodeError) as exc:
            raise web.HTTPBadRequest(text="需要有效的 JSON 请求") from exc
        if not isinstance(body, dict) or body.get("model") != name or body.get("stream") is not True:
            raise web.HTTPBadRequest(text="需要已加载的模型和流式请求")
        messages = body.get("messages")
        limit, temperature = body.get("max_tokens", 160), body.get("temperature", 0.3)
        if (not isinstance(messages, list) or not messages or
                not all(isinstance(m, dict) and m.get("role") in ("user", "assistant", "system")
                        and isinstance(m.get("content"), str) for m in messages)
                or type(limit) is not int or not 1 <= limit <= 512
                or type(temperature) not in (float, int) or not 0 < temperature <= 2):
            raise web.HTTPBadRequest(text="无效的对话请求")
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        loop = asyncio.get_running_loop()
        chunks = asyncio.Queue()
        cancelled = Event()
        job = loop.run_in_executor(executor, model.generate, messages, limit, temperature,
                                   lambda text: loop.call_soon_threadsafe(chunks.put_nowait, text), cancelled)
        job.add_done_callback(lambda _: chunks.put_nowait(None))
        try:
            while (text := await chunks.get()) is not None:
                packet = {"choices": [{"delta": {"content": text}}]}
                await response.write(("data: " + json.dumps(packet, ensure_ascii=False) + "\n\n").encode())
            job.result()
            await response.write(b"data: [DONE]\n\n")
        finally:
            cancelled.set()
            job.cancel()
        return response

    async def health(_request):
        return web.json_response({"model": name, "device": str(model.model.device)})

    async def close(_app):
        executor.shutdown(wait=True, cancel_futures=True)

    app = web.Application(client_max_size=64 * 1024)
    app.router.add_get("/health", health)
    app.router.add_post("/v1/chat/completions", chat)
    app.on_cleanup.append(close)
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=19381)
    args = parser.parse_args()
    web.run_app(create_app(QwenDialogue(args.model_dir), args.model_dir.name),
                host="127.0.0.1", port=args.port, handler_cancellation=True)
