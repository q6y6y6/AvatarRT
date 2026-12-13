"""Local WAV synthesis service for the AISHELL-3 VITS checkpoint."""
import argparse
import asyncio
from pathlib import Path
from threading import Event
from aiohttp import web

from ...worker import inference_thread

from .model import MODEL, load_model, synthesize


def create_app(model, *, voice=None, speakers=()):
    allowed = None if voice is None else {voice, *speakers}
    if allowed is not None and not allowed <= {str(i) for i in range(model.num_speakers)}:
        raise ValueError("VITS 预设音色编号超出模型范围")
    app = web.Application(client_max_size=64 * 1024)
    executor = inference_thread(app, "vits")

    async def speech(request):
        try:
            data = await request.json()
            text = data["input"]
            requested = data["voice"]
            if not isinstance(requested, str) or (allowed is not None and requested not in allowed):
                raise ValueError("需要可用的音色编号")
            speaker = int(requested)
            if data["model"] != MODEL or not isinstance(text, str) or not text.strip():
                raise ValueError("需要有效的模型名和文本")
            if not 0 <= speaker < model.num_speakers:
                raise ValueError("音色编号超出范围")
        except (KeyError, TypeError, ValueError) as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        cancelled = Event()
        try:
            audio = await asyncio.get_running_loop().run_in_executor(
                executor, synthesize, model, text, speaker, cancelled)
        finally:
            cancelled.set()
        return web.Response(body=audio, content_type="audio/wav")

    async def health(_request):
        state = {"ready": True, "model": MODEL, "device": "cpu"}
        if voice is not None:
            state["voice"] = voice
        return web.json_response(state)

    app.router.add_get("/health", health)
    app.router.add_post("/v1/audio/speech", speech)
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=19185)
    parser.add_argument("--voice", help="限制为默认音色和显式添加的音色，省略时允许模型内所有音色")
    parser.add_argument("--speakers", nargs="+", default=(), help="额外允许的音色编号")
    args = parser.parse_args()
    if args.speakers and args.voice is None:
        parser.error("--speakers 需要同时指定 --voice")
    app = create_app(load_model(args.model_dir), voice=args.voice, speakers=args.speakers)
    web.run_app(app, host="127.0.0.1", port=args.port, handler_cancellation=True)


if __name__ == "__main__":
    main()
