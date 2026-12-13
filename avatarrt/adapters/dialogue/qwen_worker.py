"""Serve one local Qwen3 checkpoint on CUDA using the chat SSE interface."""
import argparse
import asyncio
import json
from pathlib import Path
from threading import Event

from aiohttp import web

from . import MAX_CHAT_REQUEST_BYTES
from ..worker import inference_thread


class QwenDialogue:
    def __init__(self, directory, *, cuda_graph=False):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            directory, local_files_only=True, dtype=torch.float16, device_map={"": "cuda:0"}).eval()
        self.cuda_graph = cuda_graph
        self.decoder = None

    def warmup(self):
        if self.cuda_graph:
            import torch
            from .qwen_graph import GraphDecoder

            with torch.inference_mode():
                self.decoder = GraphDecoder(self.model)
        self.generate([{"role": "user", "content": "你好。"}], 2, 0.3, lambda _: None, Event())

    def generate(self, messages, limit, temperature, emit, cancelled):
        import torch
        from transformers import StoppingCriteriaList, TextStreamer

        if cancelled.is_set():
            return

        class Stream(TextStreamer):
            def on_finalized_text(self, text, stream_end=False):
                if text:
                    emit(text)

        with torch.inference_mode():
            prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                        enable_thinking=False)
            inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(self.model.device)
            stream = Stream(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
            tokens = inputs.input_ids
            last_at_limit = None
            if self.decoder is not None and tokens.size(1) + limit <= self.decoder.length:
                stream.put(tokens.cpu())
                for count, token in enumerate(self.decoder.decode(tokens, limit, temperature, cancelled), 1):
                    stream.put(token)
                    if count == limit:
                        last_at_limit = token
                stream.end()
            else:
                # Long histories keep their full context on the standard generation path.
                output = self.model.generate(
                    **inputs, max_new_tokens=limit, do_sample=True, temperature=temperature,
                    streamer=stream, return_dict_in_generate=False,
                    stopping_criteria=StoppingCriteriaList([lambda *a, **kw: cancelled.is_set()]))
                if output.size(1) == tokens.size(1) + limit:
                    last_at_limit = output[0, -1]

            # An EOS in the last available slot is still a complete answer.
            if last_at_limit is None:
                return "stop"
            eos = self.model.generation_config.eos_token_id
            stop_tokens = (eos,) if isinstance(eos, int) else eos or ()
            return "stop" if last_at_limit.item() in stop_tokens else "length"


def create_app(model, name, *, warmup=False):
    app = web.Application(client_max_size=MAX_CHAT_REQUEST_BYTES)
    executor = inference_thread(app, "qwen-dialogue", model.warmup if warmup else None)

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
        job = loop.run_in_executor(executor, model.generate, messages, limit, float(temperature),
                                   lambda text: loop.call_soon_threadsafe(chunks.put_nowait, text), cancelled)
        job.add_done_callback(lambda _: chunks.put_nowait(None))
        try:
            while (text := await chunks.get()) is not None:
                packet = {"choices": [{"delta": {"content": text}}]}
                await response.write(("data: " + json.dumps(packet, ensure_ascii=False) + "\n\n").encode())
            done = b"data: [DONE]\n\n"
            if job.result() == "length":
                done = b'data: {"choices":[{"delta":{},"finish_reason":"length"}]}\n\n' + done
            await response.write(done)
        finally:
            cancelled.set()
            job.cancel()
        return response

    async def health(_request):
        return web.json_response({"ready": True, "model": name, "device": str(model.model.device)})

    app.router.add_get("/health", health)
    app.router.add_post("/v1/chat/completions", chat)
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=19381)
    parser.add_argument("--cuda-graph", action="store_true", help="为标准 Qwen3 短上下文捕获单步解码图")
    args = parser.parse_args()
    web.run_app(create_app(QwenDialogue(args.model_dir, cuda_graph=args.cuda_graph), args.model_dir.name, warmup=True),
                host="127.0.0.1", port=args.port, handler_cancellation=True)
