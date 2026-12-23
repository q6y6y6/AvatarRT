"""Serve the offline IndexTTS 2.5 SSB0005 adapter in its own Python environment."""
import argparse
import asyncio
from io import BytesIO
import os
from pathlib import Path
import sys
import wave

from aiohttp import web
import numpy as np

from ...contracts import MAX_PHRASE_SECONDS, RATE
from ...worker import inference_thread

MODEL = "IndexTTS-2.5"
VOICE = "SSB0005_v1"
REFERENCE = "data/aishell3_SSB0005/train/wav/SSB0005/SSB00050010.wav"
ADAPTER = "results/SSB0005_lora_run001/checkpoints/epoch_008/adapter"


def load_model(lab):
    runtime = lab / "runtime"
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    # Native tokenizer and auxiliary checkpoints use paths relative to runtime.
    os.chdir(runtime)
    sys.path[:0] = [str(runtime), str(lab / "fixed_v1")]
    from indextts.infer_v2_5 import IndexTTS2
    from lora_model import attach_adapters

    model = IndexTTS2(cfg_path=str(runtime / "checkpoints/config.yaml"),
                      model_dir=str(runtime / "checkpoints"), device="cuda:0",
                      use_bf16=True, use_cuda_kernel=False, use_deepspeed=False,
                      use_accel=False, use_torch_compile=False, use_qwen_emo=False)
    voice = model.gpt
    original = voice.gpt
    voice.requires_grad_(False)
    attach_adapters(voice, adapter_path=lab / ADAPTER, checkpointing=False)
    voice.requires_grad_(False).eval()
    if voice.gpt.get_base_model() is not original or voice.inference_model.transformer is not original:
        raise RuntimeError("IndexTTS 生成路径未使用 LoRA 骨干")
    return model


def synthesize(model, reference, text):
    rate, samples = model.infer(spk_audio_prompt=str(reference), text=text, output_path=None,
                                lang="ZH", do_sample=False, num_beams=1, use_random=False)
    if (rate != RATE or samples.dtype != np.int16 or samples.ndim != 2 or samples.shape[1] != 1
            or not 0 < len(samples) <= RATE * MAX_PHRASE_SECONDS):
        raise ValueError("IndexTTS 返回的音频格式或长度无效")
    data = BytesIO()
    with wave.open(data, "wb") as wav:
        wav.setparams((1, 2, RATE, 0, "NONE", ""))
        wav.writeframes(samples.astype("<i2", copy=False).tobytes())
    return data.getvalue()


def create_app(model, reference):
    app = web.Application(client_max_size=64 * 1024)
    pool = inference_thread(app, "indextts", lambda: synthesize(model, reference, "你好。"))
    slot = asyncio.Lock()

    async def speech(request):
        try:
            data = await request.json()
        except ValueError as exc:
            raise web.HTTPBadRequest(text="需要 JSON 请求") from exc
        if (not isinstance(data, dict) or data.get("model") != MODEL or data.get("voice") != VOICE
                or data.get("response_format", "wav") != "wav" or data.get("stream", False) is not False
                or data.get("lang_code", "chinese") != "chinese"):
            raise web.HTTPBadRequest(text="需要 SSB0005_v1 中文非流式 WAV 请求")
        text = data.get("input")
        if not isinstance(text, str) or not text.strip() or len(text) > 512:
            raise web.HTTPBadRequest(text="需要 1–512 字符的非空文本")
        # A disconnected waiter must not enqueue stale work on the CUDA thread.
        async with slot:
            audio = await asyncio.get_running_loop().run_in_executor(pool, synthesize, model, reference, text)
        return web.Response(body=audio, content_type="audio/wav")

    async def health(_request):
        return web.json_response(dict(ready=True, model=MODEL, voice=VOICE, device="cuda:0", rate=RATE))

    app.router.add_get("/health", health)
    app.router.add_post("/v1/audio/speech", speech)
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True, help="IndexTTS LoRA 实验根目录")
    parser.add_argument("--voice", choices=[VOICE], default=VOICE)
    parser.add_argument("--port", type=int, default=19185)
    args = parser.parse_args()
    lab = args.model_dir.resolve(strict=True)
    app = create_app(load_model(lab), lab / REFERENCE)
    web.run_app(app, host="127.0.0.1", port=args.port, handler_cancellation=True)


if __name__ == "__main__":
    main()
