import asyncio
from contextlib import aclosing
from unittest import IsolatedAsyncioTestCase

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from avatarrt.adapters.avatar.http_avatar import StreamingHTTPAvatar
from avatarrt.adapters.contracts import MEDIA_FRAME_BYTES


class AvatarPipelineTests(IsolatedAsyncioTestCase):
    async def driver(self, handler):
        app = web.Application()
        app.router.add_get("/render-stream", handler)
        client = TestClient(TestServer(app))
        await client.start_server()
        self.addAsyncCleanup(client.close)
        return StreamingHTTPAvatar(client.session, str(client.make_url("/")), pipeline=True)

    async def test_one_future_packet_can_arrive_before_ready(self):
        blocks = [bytes([i, 0]) * (MEDIA_FRAME_BYTES // 2) for i in (1, 2)]
        blocks.append(b"xy")
        reads = []

        async def source():
            for block in blocks:
                reads.append(block)
                yield block

        async def renderer(request):
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            self.assertEqual(await ws.receive_bytes(), blocks[0])
            self.assertEqual(await ws.receive_bytes(), blocks[1])
            self.assertEqual(reads, blocks[:2])
            jpeg = b"\xff\xd8x\xff\xd9"
            for i in range(2):
                await ws.send_bytes(i.to_bytes(4, "big") + jpeg)
                await ws.send_str("ready")
            self.assertEqual(await ws.receive_bytes(), blocks[2])
            await ws.send_str("ready")
            self.assertEqual(await ws.receive_str(), "end")
            await ws.send_bytes((2).to_bytes(4, "big") + jpeg)
            await ws.send_str("done")
            return ws

        avatar = await self.driver(renderer)
        async with asyncio.timeout(2):
            pairs = [pair async for pair in avatar.render_stream(source(), lambda: 0)]
        self.assertEqual([pcm for pcm, _ in pairs], blocks)

    async def test_future_packet_does_not_validate_an_early_frame(self):
        async def source():
            yield b"a" * MEDIA_FRAME_BYTES
            yield b"b" * MEDIA_FRAME_BYTES

        async def renderer(request):
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            await ws.receive_bytes()
            await ws.receive_bytes()
            for i in range(2):
                await ws.send_bytes(i.to_bytes(4, "big") + b"\xff\xd8x\xff\xd9")
            # The second frame precedes the acknowledgement of the first block.
            return ws

        avatar = await self.driver(renderer)
        async with asyncio.timeout(2):
            async with aclosing(avatar.render_stream(source(), lambda: 0)) as frames:
                block, _ = await anext(frames)
                self.assertEqual(block, b"a" * MEDIA_FRAME_BYTES)
                with self.assertRaisesRegex(ValueError, "无效画面"):
                    await anext(frames)

    async def test_cancel_closes_pending_read_and_socket(self):
        waiting, closed, peer_closed = (asyncio.Event() for _ in range(3))

        async def source():
            try:
                yield bytes(MEDIA_FRAME_BYTES)
                waiting.set()
                await asyncio.Event().wait()
            finally:
                closed.set()

        async def renderer(request):
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            await ws.receive_bytes()
            await ws.send_bytes(bytes(4) + b"\xff\xd8x\xff\xd9")
            await ws.receive()
            peer_closed.set()
            return ws

        avatar = await self.driver(renderer)
        async with asyncio.timeout(2):
            async with aclosing(avatar.render_stream(source(), lambda: 5)) as stream:
                await anext(stream)
                await waiting.wait()
            await closed.wait()
            await peer_closed.wait()
