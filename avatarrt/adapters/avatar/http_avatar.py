"""Read JPEG frames from an independent avatar renderer."""
import asyncio
import base64
import binascii
import json
from collections.abc import AsyncIterator
from contextlib import aclosing, suppress
from copy import copy

import aiohttp

from ..contracts import AVATAR_FPS, MAX_JPEG_BYTES, MEDIA_FRAME_BYTES, InvalidMedia, ServiceError

RENDER_TIMEOUT = aiohttp.ClientTimeout(total=120, connect=3, sock_read=15)
POSTER_TIMEOUT = aiohttp.ClientTimeout(total=3)
STREAM_CLOSE_TIMEOUT = 0.5


def decode_jpeg(value: str) -> bytes:
    jpeg = base64.b64decode(value, validate=True)
    if (len(jpeg) > MAX_JPEG_BYTES
            or not jpeg.startswith(b"\xff\xd8") or not jpeg.endswith(b"\xff\xd9")):
        raise ValueError("JPEG 格式无效")
    return jpeg


class HTTPAvatar:
    def __init__(self, client: aiohttp.ClientSession, url: str):
        self.client = client
        self.url = url.rstrip("/")
        self.params = {}

    def with_expression(self, control, previous=None):
        # Services share their connection pool. Never mutate another call's render parameters.
        avatar = copy(self)
        avatar.params = {"expression": json.dumps(control, separators=(",", ":"))}
        if previous is not None:
            avatar.params["previous_expression"] = json.dumps(previous, separators=(",", ":"))
        return avatar

    async def idle_frame(self, index: int) -> tuple[bytes, int, int]:
        async with self.client.get(f"{self.url}/idle.jpg", params={"frame": index}, timeout=POSTER_TIMEOUT,
                                   allow_redirects=False) as response:
            if response.status != 200 or response.content_type != "image/jpeg":
                raise ValueError("人物驱动服务未提供待机画面")
            poster = bytearray()
            async for chunk in response.content.iter_chunked(65536):
                if len(poster) + len(chunk) > MAX_JPEG_BYTES:
                    raise ValueError("待机画面过大")
                poster.extend(chunk)
            if not poster.startswith(b"\xff\xd8") or not poster.endswith(b"\xff\xd9"):
                raise ValueError("待机画面格式无效")
            # Older renderers expose only a static poster.
            count = int(response.headers.get("X-Avatar-Frames", 1))
            fps = int(response.headers.get("X-Avatar-Fps", AVATAR_FPS))
            if not 0 <= index < count or fps != AVATAR_FPS:
                raise ValueError("待机帧元数据无效")
            return bytes(poster), count, fps

    async def render(self, pcm: bytes, start_frame: int) -> AsyncIterator[bytes]:
        try:
            async with self.client.post(
                f"{self.url}/render", params={"start_frame": start_frame, **self.params}, data=pcm,
                headers={"Content-Type": "application/octet-stream"}, timeout=RENDER_TIMEOUT,
                allow_redirects=False, read_bufsize=MAX_JPEG_BYTES * 2,
            ) as response:
                if response.status != 200:
                    raise ServiceError(f"人物驱动服务返回 HTTP {response.status}")
                if response.content_type != "application/x-ndjson":
                    raise ServiceError("人物驱动服务未返回视频帧流")
                expected = 0
                async for line in response.content:
                    event = json.loads(line)
                    kind = event["type"]
                    if kind == "done" and event["frames"] == expected:
                        return
                    if kind != "frame" or event["index"] != expected:
                        raise ValueError("视频帧顺序或结束标记无效")
                    yield decode_jpeg(event["jpeg"])
                    expected += 1
        except TimeoutError as exc:
            raise ServiceError("人物驱动服务响应超时，请重试") from exc
        except aiohttp.ClientError as exc:
            raise ServiceError("人物驱动服务连接中断或不可用，请重试") from exc
        except (ValueError, TypeError, KeyError, binascii.Error) as exc:
            raise ServiceError("人物驱动服务返回无效视频帧") from exc
        raise ServiceError("人物驱动服务提前结束，请重试")


async def renderer_io(operation):
    """Time only renderer I/O, excluding upstream synthesis and browser backpressure."""
    try:
        async with asyncio.timeout(RENDER_TIMEOUT.sock_read):
            return await operation
    except TimeoutError as exc:
        raise ServiceError("人物驱动服务响应超时，请重试") from exc
    except aiohttp.WSServerHandshakeError as exc:
        raise ServiceError(f"人物驱动流握手失败，HTTP {exc.status}") from exc
    except (aiohttp.ClientError, ConnectionError) as exc:
        raise ServiceError("人物驱动服务连接中断或不可用，请重试") from exc


async def send_audio(ws, first, blocks):
    block = first
    while block is not None:
        for pos in range(0, len(block), 4 * MEDIA_FRAME_BYTES):
            part = block[pos:pos + 4 * MEDIA_FRAME_BYTES]
            await renderer_io(ws.send_bytes(part))
            yield part
        block = await anext(blocks, None)


async def one_packet_ahead(packets):
    # Only the next packet may be in flight while the renderer finishes this one.
    next_packet = asyncio.ensure_future(anext(packets, None))
    try:
        while (packet := await next_packet) is not None:
            next_packet = asyncio.ensure_future(anext(packets, None))
            yield packet
    finally:
        next_packet.cancel()
        await asyncio.gather(next_packet, return_exceptions=True)


class StreamingHTTPAvatar(HTTPAvatar):
    """One duplex connection per phrase. Each input block is acknowledged after its frames."""

    def __init__(self, client, url, *, pipeline=False):
        super().__init__(client, url)
        self.pipeline = pipeline

    async def render_stream(self, blocks, phase):
        first = await anext(blocks)
        pending = bytearray()
        index = 0
        ws = await renderer_io(self.client.ws_connect(
            f"{self.url}/render-stream", params={"start_frame": phase(), **self.params}, max_msg_size=MAX_JPEG_BYTES + 5,
        ))
        try:
            async def receive(marker):
                nonlocal index
                while True:
                    msg = await renderer_io(ws.receive())
                    if msg.type == aiohttp.WSMsgType.TEXT and msg.data == marker:
                        return
                    if msg.type != aiohttp.WSMsgType.BINARY:
                        raise InvalidMedia("人物驱动流提前结束或返回无效标记")
                    packet = msg.data
                    jpeg = packet[4:]
                    if (int.from_bytes(packet[:4], "big") != index or not pending
                            or (marker != "done" and len(pending) < MEDIA_FRAME_BYTES)
                            or not jpeg.startswith(b"\xff\xd8") or not jpeg.endswith(b"\xff\xd9")):
                        raise InvalidMedia("人物驱动流返回无效画面")
                    pcm = bytes(pending[:MEDIA_FRAME_BYTES])
                    del pending[:len(pcm)]
                    index += 1
                    yield pcm, jpeg

            async with aclosing(send_audio(ws, first, blocks)) as packets:
                stream = one_packet_ahead(packets) if self.pipeline else packets
                async with aclosing(stream):
                    async for part in stream:
                        pending.extend(part)
                        async for pair in receive("ready"):
                            yield pair
            await renderer_io(ws.send_str("end"))
            async for pair in receive("done"):
                yield pair
            if pending:
                raise InvalidMedia("人物驱动画面提前结束")
        finally:
            # An unresponsive peer must not keep a cancelled turn alive for the default close timeout.
            with suppress(TimeoutError):
                async with asyncio.timeout(STREAM_CLOSE_TIMEOUT):
                    await ws.close()
