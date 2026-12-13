"""Loopback WebRTC example for one AvatarRT voice call."""
import argparse
import asyncio
import logging
from collections import OrderedDict
from contextlib import suppress
from pathlib import Path

from aiohttp import ClientError, ClientSession, ClientTimeout, ClientWSTimeout, WSMsgType, web
from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription, sdp
from aiortc.mediastreams import MediaStreamError
from tracks import Audio, MicrophoneStalled, Playout, Video, microphone

ROOT = Path(__file__).resolve().parent
logger = logging.getLogger(__name__)


async def picture(client, index=0):
    async with client.get("/avatar/idle.jpg", params={"frame": index}, allow_redirects=False) as response:
        if response.status != 200 or response.content_type != "image/jpeg":
            raise ValueError("no portrait")
        return await response.read(), int(response.headers.get("X-Avatar-Frames", 1))


class Idle:
    """Reuse the most recent JPEGs for the idle loop. Never block the audio clock."""

    def __init__(self, client, first, count):
        self.client = client
        self.frames = OrderedDict({0: first})
        self.period = max(1, 2 * (count - 1))
        self.size = len(first)

    async def fetch(self, phase):
        index = min(phase, self.period - phase)
        if index in self.frames:
            self.frames.move_to_end(index)
        else:
            try:
                async with asyncio.timeout(0.12):
                    frame, _ = await picture(self.client, index)
            except (ClientError, TimeoutError, ValueError):
                return next(reversed(self.frames.values()))
            self.frames[index] = frame
            self.size += len(frame)
            while self.size > 8 * 1024 * 1024 and len(self.frames) > 1:
                self.size -= len(self.frames.popitem(last=False)[1])
        return self.frames[index]


async def controls(socket, gateway, media, listening, ready):
    # Read as soon as negotiation starts. A CLOSE while a portrait is loading
    # must release the upstream slot without waiting for the model.
    async with asyncio.timeout(16):
        hello = await socket.receive()
        if hello.type != WSMsgType.TEXT:
            return
        if not ready.is_set() or hello.json() != {"type": "listen"}:
            raise ValueError("missing playback signal")
    await gateway.send_json(dict(type="voice_start", capture=1))
    listening.set()
    async for msg in socket:
        if msg.type != WSMsgType.TEXT:
            raise ValueError("invalid command")
        command = msg.json()
        if (not isinstance(command, dict) or command.get("type") not in ("interrupt", "played")
                or type(command.get("turn")) is not int):
            raise ValueError("unknown command")
        turn = media.turn
        if not turn or command["turn"] != turn:
            continue
        if command["type"] == "interrupt":
            media.clear()
            await gateway.send_json(dict(type="stop", turn=turn))
        elif media.finished:
            media.clear()
            await gateway.send_json(dict(type="played", turn=turn))
            await socket.send_json(dict(type="confirmed", turn=turn))


async def replies(socket, gateway, media):
    turn = 0
    async for msg in gateway:
        if msg.type == WSMsgType.BINARY:
            media.push(msg.data)
            continue
        if msg.type != WSMsgType.TEXT:
            break
        event = msg.json()
        kind = event["type"]
        if kind == "voice":
            if event["state"] == "speaking":
                media.clear()
            if event["state"] == "transcript":
                turn += 1
                media.clear(turn)
                ref = dict(capture=event["capture"], revision=event["revision"])
                await gateway.send_json(dict(type="ask", turn=turn, voice=ref, start_frame=media.phase))
            await socket.send_json(event)
            if event.get("stopped"):
                return
        elif event.get("turn") == media.turn:
            if kind == "end":
                media.end()
            elif kind in ("error", "text"):
                if kind == "error":
                    media.clear()
                await socket.send_json(event)


async def receipts(socket, gateway, media):
    while True:
        turn, offset, done = await media.receipts.get()
        if media.turn == turn:
            await gateway.send_json(dict(type="media_progress", turn=turn, offset=offset))
            if done and media.turn == turn:
                await socket.send_json(dict(type="tail", turn=turn))


async def run_until_done(*coroutines):
    tasks = [asyncio.create_task(coro) for coro in coroutines]
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def negotiate(socket, pc, client, gateway, media, listening, ready):
    disconnected = asyncio.Event()

    @pc.on("connectionstatechange")
    def changed():
        if pc.connectionState in {"failed", "closed"}:
            disconnected.set()

    async with asyncio.timeout(16):
        portrait = await gateway.receive()
        if gateway.close_code == 1013:
            await socket.close(code=1013, message=b"Gateway busy")
            return
        if portrait.type != WSMsgType.TEXT or portrait.json().get("type") != "portrait":
            raise ValueError("missing portrait")
        idle = Idle(client, *await picture(client))
        pc.addTrack(Audio(media))
        pc.addTrack(Video(media, idle))
        await pc.setLocalDescription(await pc.createAnswer())
        ready.set()
        await socket.send_json(dict(type="answer", sdp=pc.localDescription.sdp))
    track, = [r.track for r in pc.getReceivers() if r.track and r.track.kind == "audio"]
    await run_until_done(
        disconnected.wait(), microphone(track, gateway, listening),
        replies(socket, gateway, media),
        receipts(socket, gateway, media),
    )


async def offer_from(socket):
    async with asyncio.timeout(12):
        offer = await socket.receive_json()
    if not isinstance(offer, dict) or offer.get("type") != "offer" or not isinstance(offer.get("sdp"), str):
        raise ValueError("missing offer")
    sections = sdp.SessionDescription.parse(offer["sdp"]).media
    if sorted((m.kind, m.direction or "") for m in sections if m.port) != [
        ("audio", "sendrecv"), ("video", "recvonly")
    ] or len(sections) != 2:
        raise ValueError("one microphone and one video receiver required")
    return RTCSessionDescription(sdp=offer["sdp"], type="offer")


def create_app(port, gateway_port):
    host = f"127.0.0.1:{port}"
    upstream = f"http://127.0.0.1:{gateway_port}"
    active = set()

    @web.middleware
    async def local(request, handler):
        if request.headers.get("Host") != host:
            raise web.HTTPForbidden()
        response = await handler(request)
        if not response.prepared:
            response.headers.update({
                "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
                "Permissions-Policy": "camera=(), microphone=(self)",
                "Content-Security-Policy": "default-src 'self'; media-src 'self' blob:; "
                                           f"connect-src 'self' ws://{host}; frame-ancestors 'none'; base-uri 'none'",
            })
        return response

    async def call(request):
        if request.headers.get("Origin") != f"http://{host}":
            raise web.HTTPForbidden()
        ws = web.WebSocketResponse(max_msg_size=128 * 1024, heartbeat=15, compress=False, timeout=2)
        await ws.prepare(request)
        if active:
            await ws.close(code=1013, message=b"Busy")
            return ws
        active.add(ws)
        pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        problem = None
        try:
            await pc.setRemoteDescription(await offer_from(ws))
            async with ClientSession(upstream, timeout=ClientTimeout(total=6)) as client:
                timeout = ClientWSTimeout(ws_close=0.2)
                async with client.ws_connect("/ws?media=binary&portrait=1", timeout=timeout) as gateway:
                    media = Playout()
                    listening, ready = asyncio.Event(), asyncio.Event()
                    await run_until_done(
                        controls(ws, gateway, media, listening, ready),
                        negotiate(ws, pc, client, gateway, media, listening, ready),
                    )
        except (ConnectionError, MediaStreamError):
            pass
        except MicrophoneStalled:
            problem = "麦克风音频中断，请重新接通"
        except (ClientError, TimeoutError):
            problem = "通话服务暂不可用，请检查网关后重试"
        except Exception as exc:
            if not ws.closed:
                logger.warning("RTC call failed (%s)", type(exc).__name__)
                problem = "无法建立或保持音视频连接，请重试"
        finally:
            active.discard(ws)
            if problem and not ws.closed:
                with suppress(ConnectionError):
                    await ws.send_json(dict(type="problem", message=problem))
            await pc.close()
            await ws.close()
        return ws

    async def poster(_request):
        try:
            async with ClientSession(upstream, timeout=ClientTimeout(total=4)) as client:
                jpeg, _ = await picture(client)
            return web.Response(body=jpeg, content_type="image/jpeg")
        except (ClientError, TimeoutError, ValueError):
            raise web.HTTPBadGateway() from None

    async def asset(request):
        return web.FileResponse(ROOT / (request.path[1:] or "index.html"))

    async def shutdown(_app):
        for ws in tuple(active):
            await ws.close(code=1001, message=b"Server shutdown")

    app = web.Application(middlewares=[local])
    app.on_shutdown.append(shutdown)
    for path in ("/", "/client.js", "/style.css"):
        app.router.add_get(path, asset)
    app.router.add_get("/avatar/idle.jpg", poster)
    app.router.add_get("/call", call)
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gateway-port", type=int, default=8765)
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    web.run_app(create_app(args.port, args.gateway_port), host="127.0.0.1", port=args.port,
                handler_cancellation=True, access_log=None)
