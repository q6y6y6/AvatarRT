"""Serve phrase-local incremental renderers on a single inference thread."""
import asyncio
import base64
import json

from aiohttp import web

from ..contracts import AVATAR_FPS, MAX_AVATAR_AUDIO_BYTES, MEDIA_FRAME_BYTES
from ..worker import inference_thread, stream_io
from .expression import expression


def create_app(engine, *, warmup=None, expressions=False):
    app = web.Application(client_max_size=MAX_AVATAR_AUDIO_BYTES + 1)
    executor = inference_thread(app, engine.name, warmup)
    lock = asyncio.Lock()

    def integer(request, name):
        try:
            value = int(request.query.get(name, 0))
            if value < 0:
                raise ValueError
            return value
        except ValueError:
            raise web.HTTPBadRequest(text=name) from None

    async def idle(request):
        index = integer(request, "frame")
        if index >= len(engine.idle):
            raise web.HTTPNotFound()
        return web.Response(body=engine.idle[index], content_type="image/jpeg",
                            headers={"X-Avatar-Fps": str(AVATAR_FPS), "X-Avatar-Frames": str(len(engine.idle))})

    async def health(request):
        return web.json_response(dict(ready=True, backend=engine.name, model=engine.name, device="cuda", fps=AVATAR_FPS,
                                      source_frames=len(engine.idle), avatar=engine.avatar_id, **engine.details))

    async def render(request):
        start = integer(request, "start_frame")
        args = (start,)
        for key in ("expression", "previous_expression"):
            if key not in request.query:
                continue
            raw = request.query[key]
            if (not expressions or "expression" not in request.query or len(raw) > 512
                    or len(request.query.getall(key)) != 1):
                raise web.HTTPBadRequest(text="unsupported expression")
            try:
                args += (expression(json.loads(raw)),)
            except (ValueError, RecursionError):
                raise web.HTTPBadRequest(text="invalid expression") from None
        stream = request.method == "GET"
        if stream:
            response = web.WebSocketResponse(max_msg_size=4 * MEDIA_FRAME_BYTES + 1)
        else:
            if request.content_type != "application/octet-stream":
                raise web.HTTPUnsupportedMediaType()
            pcm = await request.read()
            if not pcm or len(pcm) % 2:
                raise web.HTTPBadRequest(text="invalid PCM")
            response = web.StreamResponse(headers={"Content-Type": "application/x-ndjson"})

        loop = asyncio.get_running_loop()
        async with lock:
            opening = loop.run_in_executor(executor, engine.open, *args)
            try:
                phrase = await asyncio.shield(opening)
                await stream_io(request, response.prepare(request))
                size = index = 0
                while True:
                    final = True
                    if stream:
                        msg = await stream_io(request, response.receive(), receiving=True)
                        final = msg.type == web.WSMsgType.TEXT and msg.data == "end"
                        if final:
                            pcm = b""
                        elif msg.type == web.WSMsgType.BINARY and msg.data:
                            pcm = msg.data
                        else:
                            break
                    size += len(pcm)
                    if (not size or size > MAX_AVATAR_AUDIO_BYTES or len(pcm) % 2
                            or (stream and len(pcm) > 4 * MEDIA_FRAME_BYTES)):
                        if stream:
                            await stream_io(request, response.close(code=1008, message=b"invalid PCM"))
                            break
                        raise web.HTTPBadRequest(text="invalid PCM")
                    frames = phrase.push(pcm, final)
                    while (frame := await loop.run_in_executor(executor, next, frames, None)) is not None:
                        if stream:
                            await stream_io(request, response.send_bytes(index.to_bytes(4, "big") + frame))
                        else:
                            event = dict(type="frame", index=index, jpeg=base64.b64encode(frame).decode())
                            await stream_io(request, response.write((json.dumps(event) + "\n").encode()))
                        index += 1
                    if stream:
                        await stream_io(request, response.send_str("done" if final else "ready"))
                    if final:
                        if not stream:
                            event = dict(type="done", frames=index)
                            await stream_io(request, response.write((json.dumps(event) + "\n").encode()))
                        break
            finally:
                opened = await opening
                await asyncio.shield(loop.run_in_executor(executor, opened.close))
        return response

    app.router.add_get("/health", health)
    app.router.add_get("/idle.jpg", idle)
    app.router.add_post("/render", render)
    app.router.add_get("/render-stream", render)
    return app
