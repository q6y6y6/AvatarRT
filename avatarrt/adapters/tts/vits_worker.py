"""Local WAV synthesis service for the AISHELL-3 VITS checkpoint."""
import argparse
import asyncio
import wave
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from threading import Event

import numpy as np
from aiohttp import web

MODEL = "vits-icefall-zh-aishell3"


def load_model(directory):
    import sherpa_onnx as sherpa

    rules = ("phone.fst", "date.fst", "number.fst")
    for name in ("model.onnx", "tokens.txt", "lexicon.txt", *rules):
        if not (directory / name).is_file():
            raise FileNotFoundError(directory / name)
    config = sherpa.OfflineTtsConfig()
    config.model.vits.model = str(directory / "model.onnx")
    config.model.vits.tokens = str(directory / "tokens.txt")
    config.model.vits.lexicon = str(directory / "lexicon.txt")
    config.model.num_threads = 2
    config.rule_fsts = ",".join(str(directory / name) for name in rules)
    return sherpa.OfflineTts(config)


def synthesize(model, text, speaker, cancelled):
    audio = model.generate(text, sid=speaker, callback=lambda samples, progress: int(not cancelled.is_set()))
    samples = np.asarray(audio.samples)
    if not samples.size:
        raise ValueError("模型未返回语音")
    output = BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setparams((1, 2, audio.sample_rate, 0, "NONE", "not compressed"))
        wav.writeframes(np.rint(np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
    return output.getvalue()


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=19185)
    args = parser.parse_args()
    web.run_app(create_app(load_model(args.model_dir)), host="127.0.0.1", port=args.port,
                handler_cancellation=True)
