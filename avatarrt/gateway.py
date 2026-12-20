"""Loopback web gateway. Each accepted socket owns one portrait lease and one call."""
import asyncio
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import AsyncExitStack
from pathlib import Path
from typing import NamedTuple

from aiohttp import ClientError, ClientSession, ClientTimeout, DummyCookieJar, WSServerHandshakeError, web

from .adapters import Avatar, Dialogue, Speech, VoiceActivityDetector
from .adapters.avatar.expression import TAGS
from .metrics import Metrics
from .protocol import conversation
from .vp8 import VP8Encoder

ASSETS = Path(__file__).with_name("web")
OPEN_TIMEOUT = 15
CLOSE_TIMEOUT = 1
PROBE_TIMEOUT = ClientTimeout(total=2)
LIBRARY_ROUTES = (
    ("GET", "/api/avatars"),
    ("POST", "/api/avatars"),
    ("PUT", "/api/avatars/next"),
    ("PATCH", "/api/avatars/{id:[0-9a-f]{64}}"),
    ("DELETE", "/api/avatars/{id:[0-9a-f]{64}}"),
    ("GET", "/api/avatars/{id:[0-9a-f]{64}}/preview"),
    ("POST", "/api/avatars/{id:[0-9a-f]{64}}/prepare"),
    ("GET", "/api/avatar-jobs/{id:[0-9a-f]{32}}"),
)


class CallSocket(web.WebSocketResponse):
    _first_command = None

    async def wait_for_portrait(self, opening):
        # A caller can hang up while the worker loads. Older clients may send
        # voice_start immediately, so retain that first command for conversation().
        loading = asyncio.create_task(opening)
        first = asyncio.create_task(anext(self, None))
        try:
            await asyncio.wait((loading, first), return_when=asyncio.FIRST_COMPLETED)
            if self.closed:
                return None, None
            return await loading
        finally:
            first.cancel()
            loading.cancel()
            await asyncio.gather(first, loading, return_exceptions=True)
            if not first.cancelled():
                self._first_command = first.result()

    async def __anext__(self):
        if self._first_command is None:
            return await super().__anext__()
        command, self._first_command = self._first_command, None
        return command

    # aiohttp also initiates a close when a packet exceeds the size limit. In every
    # case, closing the call must not wait for a stalled outbound video queue.
    async def close(self, *, code=1000, message=b"", drain=False):
        return await super().close(code=code, message=message, drain=drain)


class Services(NamedTuple):
    dialogue: Dialogue
    speakers: dict[str, Speech]
    avatar: Avatar
    pause_detectors: dict[int, Callable[[], VoiceActivityDetector]] | None = None
    avatar_emotions: bool = False


def create_gateway(recognizer, detector_factory, make_services, *, avatar_url, probes,
                   buffer_ms, max_sessions, public_origin, library, trim_opening, video_codec="jpeg"):
    avatar_url = avatar_url.rstrip("/")
    sockets = set()
    stats = Metrics()
    client = services = video_pool = None

    @web.middleware
    async def same_origin(request, handler):
        origin = request.headers.get("Origin")
        expected = public_origin or f"{request.scheme}://{request.host}"
        if origin and origin != expected:
            raise web.HTTPForbidden(text="请从服务主页访问")
        return await handler(request)

    async def headers(request, response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(self)"
        if not request.path.startswith("/assets/"):
            response.headers["Cache-Control"] = "no-store"

    async def open_clients(_app):
        nonlocal client, services, video_pool
        timeout = ClientTimeout(total=90, connect=5, sock_read=30)
        try:
            async with ClientSession(timeout=timeout, cookie_jar=DummyCookieJar()) as client:
                services = make_services(client)
                if video_codec == "vp8":
                    # Native frame buffers can stay in each thread's allocator after a turn.
                    video_pool = ThreadPoolExecutor(max_workers=max_sessions, thread_name_prefix="avatarrt-vp8")
                yield
        finally:
            if video_pool is not None:
                video_pool.shutdown(wait=False, cancel_futures=True)
            recognizer.close()

    def vp8_stream():
        encoder = VP8Encoder()
        loop = asyncio.get_running_loop()

        async def encode(jpeg):
            return await loop.run_in_executor(video_pool, encoder.encode, jpeg)

        return encode

    async def shutdown(_app):
        await asyncio.gather(*(ws.close(code=1001, message=b"Server shutdown")
                               for ws in tuple(sockets) if ws.prepared), return_exceptions=True)

    async def index(request):
        if buffer_ms != 320 and "buffer_ms" not in request.query:
            # Preserve a prefix stripped by a trusted reverse proxy.
            query = request.rel_url.update_query(buffer_ms=buffer_ms).raw_query_string
            raise web.HTTPFound(location="?" + query)
        return web.FileResponse(ASSETS / "index.html")

    async def health(_request):
        return web.json_response({"status": "ok"})

    async def probe(url, headers=None, *, library=False):
        try:
            async with client.get(url, headers=headers, timeout=PROBE_TIMEOUT, allow_redirects=False) as response:
                if response.status != 200:
                    return False
                data = await response.json()
                if not isinstance(data, dict):
                    return False
                if library:
                    return isinstance(data.get("items"), list)
                if "ready" in data or "status" in data:
                    return (data.get("ready", True) is True
                            and data.get("status", "ok") in ("ok", "healthy", "ready"))
                # External servers may expose a model list or OpenAPI schema instead.
                models = data.get("data")
                return bool(data.get("model") or data.get("openapi") or (isinstance(models, list) and models))
        except (ClientError, TimeoutError, ValueError):
            return False

    async def ready(_request):
        states = await asyncio.gather(*(probe(*target) for target in probes.values()))
        ok = all(states)
        return web.json_response(dict(ready=ok, services=dict(zip(probes, states, strict=True)),
                                      sessions=len(sockets), max_sessions=max_sessions),
                                 status=200 if ok else 503)

    async def capabilities(_request):
        available = library and await probe(avatar_url + "/api/avatars", library=True)
        speakers = list(services.speakers) if len(services.speakers) > 1 else []
        return web.json_response(dict(voice=True, voice_ack=True, voice_hold=True, library=available,
                                      voice_pause_ms=sorted(services.pause_detectors or ()),
                                      emotions=TAGS if services.avatar_emotions else [],
                                      binary_media=True, speakers=speakers, buffer_ms=buffer_ms,
                                      max_sessions=max_sessions, video_codec=video_codec))

    async def metrics(_request):
        return web.Response(text=stats.prometheus(len(sockets), max_sessions),
                            headers={"Content-Type": "text/plain; version=0.0.4; charset=utf-8"})

    async def avatar_poster(request):
        try:
            index = int(request.query.get("frame", "0"))
            if index < 0:
                raise ValueError
        except ValueError:
            raise web.HTTPBadRequest(text="无效的待机帧") from None
        try:
            poster, count, fps = await services.avatar.idle_frame(index)
        except (ClientError, TimeoutError, ValueError) as exc:
            raise web.HTTPBadGateway(text="人物待机画面暂不可用") from exc
        return web.Response(body=poster, content_type="image/jpeg",
                            headers={"X-Avatar-Frames": str(count), "X-Avatar-Fps": str(fps)})

    async def open_portrait(stack, ws):
        async def load():
            lease = await stack.enter_async_context(client.ws_connect(avatar_url + "/portrait-session"))
            portrait = await lease.receive_json()
            if not isinstance(portrait, dict):
                raise ValueError("无效的人物信息")
            return portrait, lease

        try:
            async with asyncio.timeout(OPEN_TIMEOUT):
                portrait, lease = await ws.wait_for_portrait(load())
                if lease is None:
                    return None
        except WSServerHandshakeError as exc:
            if exc.status == 404:  # Compatible renderers without a portrait library.
                return None
            if exc.status in (409, 429, 503):
                stats.refused += 1
                await ws.close(code=1013, message=b"Portrait busy")
                return None
            raise

        async def watch_worker():
            async for _ in lease:
                pass
            await ws.close(code=1011, message=b"Avatar worker disconnected")

        async def stop_watcher(task):
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        stack.push_async_callback(stop_watcher, asyncio.create_task(watch_worker()))
        return portrait

    async def connect(request):
        media = request.query.get("media", "json")
        if media not in ("json", "binary") and not (media == "vp8" and video_codec == "vp8"):
            raise web.HTTPBadRequest(text="此网关不支持所选的音画格式")
        ws = CallSocket(max_msg_size=8192, heartbeat=30, compress=False, timeout=CLOSE_TIMEOUT)
        if not ws.can_prepare(request).ok:
            raise web.HTTPBadRequest(text="需要 WebSocket 连接")
        if len(sockets) >= max_sessions:
            stats.refused += 1
            await ws.prepare(request)
            await ws.close(code=1013, message=b"Session limit reached")
            return ws

        # Count the handshake before yielding so pending model loads also occupy capacity.
        sockets.add(ws)
        try:
            await ws.prepare(request)
            async with AsyncExitStack() as stack:
                try:
                    portrait = await open_portrait(stack, ws)
                except (ClientError, TimeoutError, TypeError, ValueError):
                    await ws.close(code=1011, message=b"Avatar unavailable")
                    return ws
                if ws.closed:
                    return ws
                stats.accepted += 1
                if request.query.get("portrait") == "1":
                    await ws.send_json(dict(type="portrait", portrait=portrait))
                await conversation(ws, services, recognizer, detector_factory, stats,
                                   binary=media != "json", trim_opening=trim_opening,
                                   encoder_factory=vp8_stream if media == "vp8" else None)
        finally:
            sockets.discard(ws)
            # Drop unsent media so a stalled reader cannot retain this connection's TCP buffer.
            transport = request.transport
            if transport is not None and transport.get_write_buffer_size():
                transport.abort()
        return ws

    async def proxy_library(request):
        try:
            async with client.request(request.method, avatar_url + request.path,
                                      headers={"Content-Type": request.headers.get("Content-Type", "application/octet-stream")},
                                      data=request.content if request.can_read_body else None,
                                      allow_redirects=False) as response:
                return web.Response(status=response.status, body=await response.read(),
                                    content_type=response.content_type)
        except (ClientError, TimeoutError) as exc:
            raise web.HTTPBadGateway(text="人物库暂不可用，请稍后重试") from exc

    app = web.Application(middlewares=[same_origin])
    app.cleanup_ctx.append(open_clients)
    app.on_shutdown.append(shutdown)
    app.on_response_prepare.append(headers)
    if library:
        for method, path in LIBRARY_ROUTES:
            app.router.add_route(method, path, proxy_library)
    app.router.add_get("/", index)
    app.router.add_get("/health", health)
    app.router.add_get("/ready", ready)
    app.router.add_get("/metrics", metrics)
    app.router.add_get("/api/capabilities", capabilities)
    app.router.add_get("/avatar/idle.jpg", avatar_poster)
    app.router.add_get("/ws", connect)
    app.router.add_static("/assets", ASSETS)
    return app
