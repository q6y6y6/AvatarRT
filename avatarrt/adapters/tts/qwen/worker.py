"""Serve a local Qwen3-TTS CustomVoice model through the WAV speech interface."""
import argparse
import asyncio
from pathlib import Path
from threading import Event
from aiohttp import web

from ...worker import inference_thread, stream_io

from .model import QwenSpeech, SpeechLimitExceeded


def create_app(engine, name, voice, *, speakers=(), warmup=False):
    def prepare():
        engine.synthesize("你好。", voice, Event())

    allowed = {voice, *speakers}
    app = web.Application(client_max_size=64 * 1024)
    executor = inference_thread(app, "qwen-tts", prepare if warmup else None)
    synthesis_lock = asyncio.Lock()

    async def speech(request):
        try:
            data = await request.json()
        except (ValueError, UnicodeError) as exc:
            raise web.HTTPBadRequest(text="需要有效的 JSON 请求") from exc
        if (not isinstance(data, dict) or data.get("model") != name
                or not isinstance(data.get("voice"), str) or data["voice"] not in allowed
                or not isinstance(data.get("input"), str) or not data["input"].strip()):
            raise web.HTTPBadRequest(text="需要已加载的模型、预设音色和有效文本")
        speaker = data["voice"]
        cancelled = Event()
        loop = asyncio.get_running_loop()
        async with synthesis_lock:
            if data.get("stream") is True and data.get("response_format") == "pcm":
                response = None
                chunks = engine.chunks(data["input"], speaker, cancelled)
                try:
                    part = await loop.run_in_executor(executor, next, chunks, None)
                    if part is None:
                        raise web.HTTPBadGateway(text="模型未返回语音")
                    response = web.StreamResponse(headers={"Content-Type": "application/octet-stream",
                                                           "X-PCM-Rate": str(part[1])})
                    await stream_io(request, response.prepare(request))
                    while part is not None:
                        await stream_io(request, response.write(part[0]))
                        part = await loop.run_in_executor(executor, next, chunks, None)
                    await stream_io(request, response.write_eof())
                    return response
                except SpeechLimitExceeded as exc:
                    if response is None:
                        raise web.HTTPBadGateway(text=str(exc)) from exc
                    # Never acknowledge a partial PCM sentence with a clean EOF.
                    if request.transport is not None:
                        request.transport.abort()
                    raise asyncio.CancelledError from exc
                finally:
                    cancelled.set()
                    await asyncio.shield(loop.run_in_executor(executor, chunks.close))
            try:
                wav = await loop.run_in_executor(executor, engine.synthesize, data["input"], speaker, cancelled)
            except SpeechLimitExceeded as exc:
                raise web.HTTPBadGateway(text=str(exc)) from exc
            finally:
                cancelled.set()
            return web.Response(body=wav, content_type="audio/wav")

    async def health(_request):
        return web.json_response({"ready": True, "model": name, "voice": voice, "device": "cuda"})

    app.router.add_get("/health", health)
    app.router.add_post("/v1/audio/speech", speech)
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--voice", default="Serena")
    parser.add_argument("--speakers", nargs="+", default=(), help="额外开放的模型预设音色")
    parser.add_argument("--port", type=int, default=19382)
    args = parser.parse_args()
    engine = QwenSpeech(args.model_dir)
    app = create_app(engine, args.model_dir.name, args.voice, speakers=args.speakers, warmup=True)
    web.run_app(app, host="127.0.0.1", port=args.port, handler_cancellation=True)


if __name__ == "__main__":
    main()
