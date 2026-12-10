import argparse
import asyncio
import base64
import json
from copy import copy
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import perf_counter_ns
from uuid import uuid4
from aiohttp import web
from ..library import Library
from .features import PhraseFeatures
from ...contracts import AVATAR_FPS, MAX_AVATAR_AUDIO_BYTES, MEDIA_FRAME_BYTES
from .renderer import BATCH_SIZE, Wav2LipRenderer, render_device


def create_app(renderer, first_batch=BATCH_SIZE, *, stream_batch=BATCH_SIZE, profile=False):
    if first_batch > stream_batch:
        raise ValueError("流式首批不能大于稳态批量")
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="wav2lip")
    render_lock = asyncio.Lock()

    async def health(_request):
        return web.json_response({"ready": True, "backend": "wav2lip", "fps": AVATAR_FPS, "source_frames": renderer.frame_count,
                                  "model": f"wav2lip{renderer.face_size}", "face_size": renderer.face_size,
                                  "device": renderer.device, "avatar": renderer.avatar})

    @lru_cache(maxsize=64)
    def idle_jpeg(directory, index):
        return (directory / f"{index}.jpg").read_bytes()

    async def idle(request):
        try:
            index = int(request.query.get("frame", "0"))
        except ValueError:
            raise web.HTTPBadRequest(text="无效的待机帧")
        if not 0 <= index < renderer.frame_count:
            raise web.HTTPNotFound()
        jpeg = await asyncio.to_thread(idle_jpeg, renderer.directory, index)
        return web.Response(body=jpeg, content_type="image/jpeg", headers={
            "Cache-Control": "no-store", "X-Avatar-Frames": str(renderer.frame_count),
            "X-Avatar-Fps": str(AVATAR_FPS),
        })

    async def render(request, model=renderer):
        renderer = copy(model)
        if request.content_type != "application/octet-stream":
            raise web.HTTPUnsupportedMediaType(text="需要 application/octet-stream")
        pcm = await request.read()
        try:
            start_frame = int(request.query.get("start_frame", "0"))
        except ValueError:
            raise web.HTTPBadRequest(text="无效的起始帧")
        if start_frame < 0 or not pcm or len(pcm) % 2:
            raise web.HTTPBadRequest(text="需要单声道 22050 Hz PCM16 和有效的起始帧")

        loop = asyncio.get_running_loop()
        count = (len(pcm) + MEDIA_FRAME_BYTES - 1) // MEDIA_FRAME_BYTES
        async with render_lock:
            mel = await loop.run_in_executor(executor, renderer.features, pcm)
            response = web.StreamResponse(headers={"Content-Type": "application/x-ndjson"})
            await response.prepare(request)
            for first in range(0, count, BATCH_SIZE):
                batch = await loop.run_in_executor(executor, renderer.batch, mel, start_frame,
                                                   first, min(BATCH_SIZE, count - first))
                for index, frame in enumerate(batch, first):
                    event = {"type": "frame", "index": index, "jpeg": base64.b64encode(frame).decode()}
                    await response.write((json.dumps(event) + "\n").encode())
            await response.write((json.dumps({"type": "done", "frames": count}) + "\n").encode())
        return response

    async def render_stream(request, model=renderer):
        renderer = copy(model)
        try:
            start = int(request.query.get("start_frame", "0"))
            if start < 0:
                raise ValueError
        except ValueError:
            raise web.HTTPBadRequest(text="无效的起始帧")
        ws = web.WebSocketResponse(max_msg_size=4 * MEDIA_FRAME_BYTES + 1)
        await ws.prepare(request)
        features = PhraseFeatures()
        loop = asyncio.get_running_loop()

        trace = None
        if profile:
            trace = {"request": request.query.get("trace_id") or uuid4().hex, "phase_ns": perf_counter_ns()}

        # Start once the peer supplies the phase, while it sends the initial PCM.
        encoder_trace = {} if profile else None
        opening = (loop.run_in_executor(executor, renderer.opening_faces, start, encoder_trace)
                   if renderer.prefetch_face and first_batch <= 2 else None)

        def process(final):
            yield from features.batches(renderer, start, stream_batch, final, first_batch, trace)

        index = 0
        try:
            async for msg in ws:
                final = msg.type == web.WSMsgType.TEXT and msg.data == "end"
                if final:
                    pcm = b""
                elif msg.type == web.WSMsgType.BINARY:
                    pcm = msg.data
                else:
                    break
                if ((not final and not pcm) or len(pcm) % 2 or (final and not features.size)
                        or features.size + len(pcm) > MAX_AVATAR_AUDIO_BYTES):
                    await ws.close(code=1008, message=b"Invalid PCM")
                    return ws
                if trace is not None and index < 6:
                    trace.setdefault("first_packet_ns", perf_counter_ns())
                    trace["context_packet_ns"] = perf_counter_ns()
                features.push(pcm, final)
                if not features.next_batch(stream_batch, final, first_batch) and not final:
                    await ws.send_str("ready")
                    continue
                if trace is not None and index < 6:
                    trace["context_ready_ns"] = perf_counter_ns()
                if opening is not None:
                    features.opening_faces = await opening
                    opening = None
                    if profile:
                        trace.update(encoder_trace)
                batches = process(final)
                while True:
                    async with render_lock:
                        frames = await loop.run_in_executor(executor, next, batches, None)
                    if frames is None:
                        break
                    for frame in frames:
                        await ws.send_bytes(index.to_bytes(4, "big") + frame)
                        index += 1
                await ws.send_str("done" if final else "ready")
                if final:
                    break
        finally:
            if opening is not None:
                # A queued prefetch can be cancelled; a running batch owns only its two frames.
                if not opening.cancel() and not opening.cancelled():
                    opening.exception()
            # The request owns features. An already-running executor batch releases
            # its references when it returns; do not mutate it across threads.
        await ws.close()
        return ws

    async def close(_app):
        executor.shutdown(wait=True, cancel_futures=True)

    app = web.Application(client_max_size=MAX_AVATAR_AUDIO_BYTES + 1)
    app.router.add_get("/health", health)
    app.router.add_get("/idle.jpg", idle)
    app.router.add_post("/render", render)
    app.router.add_get("/render-stream", render_stream)
    app.on_cleanup.append(close)
    return app


def main():
    parser = argparse.ArgumentParser(description="AvatarRT Wav2Lip 人物驱动")
    parser.add_argument("--original-root", type=Path, help="使用原版 96×96 模型源码及官方 SD-NOGAN 权重")
    parser.add_argument("--device", choices=("default", "cuda"), default="default")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--engine-root", type=Path, required=True)
    parser.add_argument("--detector-weights", type=Path, required=True)
    parser.add_argument("--port", type=int, default=19184)
    parser.add_argument("--prefetch-face", action="store_true", help="流式首批为 1 或 2 帧时预编码本句前两帧（Wav2Lip256）")
    parser.add_argument("--frame-timings", type=argparse.FileType("a", encoding="utf-8"),
                        help="将渲染批量与逐帧合成耗时追加到 JSONL 文件")
    parser.add_argument("--stream-batch", type=int, choices=(2, BATCH_SIZE), default=BATCH_SIZE,
                        help="流式稳态推理批量，整句接口不受影响")
    parser.add_argument("--first-batch", type=int, choices=(1, 2, BATCH_SIZE), default=BATCH_SIZE,
                        help="流式句段开头的推理批量，之后恢复常规批量")
    parser.add_argument("--library-dir", type=Path, help="人物库目录，默认位于人物原片旁的 avatar-library")
    args = parser.parse_args()
    video = args.video.resolve()
    library_dir = (args.library_dir or video.parent / "avatar-library").resolve()
    if args.first_batch > args.stream_batch:
        parser.error("--first-batch 不能大于 --stream-batch")
    directory = library_dir / "wav2lip"
    directory.mkdir(parents=True, exist_ok=True)
    try:
        renderer = Wav2LipRenderer(args.video, args.weights, args.engine_root, args.detector_weights,
                                   directory, args.original_root, args.device, args.prefetch_face,
                                   args.frame_timings)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    app = create_app(renderer, args.first_batch, stream_batch=args.stream_batch,
                     profile=args.frame_timings is not None)
    Library(library_dir, renderer, "wav2lip", video).install(app)
    web.run_app(app, host="127.0.0.1", port=args.port, handler_cancellation=True)


if __name__ == "__main__":
    main()
