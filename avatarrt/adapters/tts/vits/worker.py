"""Local WAV synthesis service for the AISHELL-3 VITS checkpoint."""
import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from aiohttp import web

from .model import MODEL, load_model, synthesize


def create_app(model):
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vits")

    async def speech(request):
        try:
            data = await request.json()
            text = data["input"]
            voice = data["voice"]
            if not isinstance(voice, str):
                raise ValueError("音色需为十进制编号")
            speaker = int(voice)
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

    async def close(_app):
        executor.shutdown(wait=True, cancel_futures=True)

    app = web.Application()
    app.router.add_post("/v1/audio/speech", speech)
    app.on_cleanup.append(close)
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=19185)
    args = parser.parse_args()
    web.run_app(create_app(load_model(args.model_dir)), host="127.0.0.1", port=args.port,
                handler_cancellation=True)


if __name__ == "__main__":
    main()
