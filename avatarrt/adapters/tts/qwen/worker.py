"""Serve a local Qwen3-TTS CustomVoice model through the WAV speech interface."""
import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from aiohttp import web

from .model import QwenSpeech


def create_app(engine, name, voice):
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="qwen-tts")
    synthesis_lock = asyncio.Lock()

    async def speech(request):
        try:
            data = await request.json()
        except (ValueError, UnicodeError) as exc:
            raise web.HTTPBadRequest(text="需要有效的 JSON 请求") from exc
        if (not isinstance(data, dict) or data.get("model") != name or data.get("voice") != voice
                or not isinstance(data.get("input"), str) or not data["input"].strip()):
            raise web.HTTPBadRequest(text="需要已加载的模型、预设音色和有效文本")
        cancelled = Event()
        loop = asyncio.get_running_loop()
        async with synthesis_lock:
            if data.get("stream") is True and data.get("response_format") == "pcm":
                chunks = engine.chunks(data["input"], voice, cancelled)
                try:
                    part = await loop.run_in_executor(executor, next, chunks, None)
                    if part is None:
                        raise web.HTTPBadGateway(text="模型未返回语音")
                    response = web.StreamResponse(headers={"Content-Type": "application/octet-stream",
                                                           "X-PCM-Rate": str(part[1])})
                    await response.prepare(request)
                    while part is not None:
                        await response.write(part[0])
                        part = await loop.run_in_executor(executor, next, chunks, None)
                    await response.write_eof()
                    return response
                finally:
                    cancelled.set()
                    await loop.run_in_executor(executor, chunks.close)
            try:
                wav = await loop.run_in_executor(executor, engine.synthesize, data["input"], voice, cancelled)
            finally:
                cancelled.set()
            return web.Response(body=wav, content_type="audio/wav")

    async def health(_request):
        return web.json_response({"model": name, "voice": voice, "device": "cuda"})

    async def close(_app):
        executor.shutdown(wait=True, cancel_futures=True)

    app = web.Application(client_max_size=64 * 1024)
    app.router.add_get("/health", health)
    app.router.add_post("/v1/audio/speech", speech)
    app.on_cleanup.append(close)
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--voice", default="Serena")
    parser.add_argument("--port", type=int, default=19382)
    args = parser.parse_args()
    engine = QwenSpeech(args.model_dir)
    engine.synthesize("你好。", args.voice, Event())
    web.run_app(create_app(engine, args.model_dir.name, args.voice), host="127.0.0.1",
                port=args.port, handler_cancellation=True)


if __name__ == "__main__":
    main()
