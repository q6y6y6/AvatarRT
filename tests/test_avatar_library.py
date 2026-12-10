import asyncio
import contextlib
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, skipUnless
from importlib.util import find_spec

from aiohttp import FormData, web
from aiohttp.test_utils import TestClient, TestServer


@skipUnless(find_spec("cv2"), "requires the avatar environment")
class AvatarLibraryTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        import cv2
        import numpy as np
        from avatarrt.adapters.avatar.library import Library

        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name, shade in (("a", 100), ("b", 200)):
            writer = cv2.VideoWriter(str(self.root / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25, (64, 64))
            writer.write(np.full((64, 64, 3), shade, np.uint8))
            writer.release()

        class Engine:
            version = "1"
            broken = False

            def prepare_portrait(self, path, *, rebuild=False, progress=None):
                if self.broken and not rebuild:
                    raise ValueError("损坏的缓存")
                self.broken = False
                return path

            def apply_portrait(self, portrait):
                self.loaded = portrait

        self.engine = Engine()
        self.catalog = Library(self.root / "library", self.engine, "ditto", self.root / "a.mp4")
        app = web.Application()
        self.catalog.install(app)
        self.client = TestClient(TestServer(app))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)

    def test_retry_cleans_only_selected_portrait_staging(self):
        from avatarrt.adapters.avatar.portrait import prepare_cache

        target = self.root / "portrait"
        staging = self.root / ".portrait.preparing"
        staging.mkdir()
        (staging / "incomplete.jpg").touch()
        other = self.root / ".other.preparing"
        other.mkdir()
        with prepare_cache(target, True) as work:
            self.assertFalse((work / "incomplete.jpg").exists())
            (work / "complete").mkdir()
            (work / "complete").rename(target)
        self.assertFalse(staging.exists())
        self.assertTrue(other.exists())
        with prepare_cache(target, False) as work:
            self.assertIsNone(work)

    async def upload(self, data):
        form = FormData()
        form.add_field("name", "人物 B")
        form.add_field("video", data, filename="example.mp4", content_type="video/mp4")
        return await self.client.post("/api/avatars", data=form)

    async def test_queue_switch_recovery_and_retry(self):
        data = (self.root / "b.mp4").read_bytes()
        key = (await (await self.upload(data)).json())["id"]
        self.assertEqual((await (await self.upload(data)).json())["id"], key)
        start = f"/api/avatars/{key}/prepare"
        old = self.catalog.active
        async with self.client.ws_connect("/portrait-session") as ws:
            self.assertEqual((await ws.receive_json())["active"], old)
            create = await self.client.post(start, json={"backend": "ditto"})
            token = (await create.json())["job"]
            repeat = await self.client.post(start, json={"backend": "ditto"})
            self.assertEqual((await repeat.json())["job"], token)
            self.assertEqual(self.catalog.job(key)["state"], "queued")
            self.assertEqual((await self.client.put("/api/avatars/next", json={"id": key})).status, 409)
        await asyncio.gather(*self.catalog.tasks)
        self.assertEqual((await self.client.put("/api/avatars/next", json={"id": key})).status, 200)
        self.engine.broken = True
        async with self.client.ws_connect("/portrait-session") as ws:
            result = await ws.receive_json()
            self.assertEqual(result["active"], old)
            self.assertIn("损坏", result["error"])
        await self.client.post(start, json={"backend": "ditto"})
        await asyncio.gather(*self.catalog.tasks)
        await self.client.put("/api/avatars/next", json={"id": key})
        async with self.client.ws_connect("/portrait-session") as ws:
            self.assertEqual((await ws.receive_json())["active"], key)

    async def test_rejected_import_leaves_library_untouched(self):
        self.assertEqual((await self.upload(b"invalid")).status, 400)
        result = await self.client.get("/api/avatars")
        self.assertEqual(len((await result.json())["items"]), 1)
        self.assertFalse(any(p.is_dir() for p in self.catalog.root.iterdir()))
        denied = await self.client.put("/api/avatars/next", json={"id": self.catalog.active},
                                       headers={"Origin": "http://different.test"})
        self.assertEqual(denied.status, 403)

    async def test_partial_multipart_is_removed_after_disconnect(self):
        address = self.client.make_url("/")
        _, writer = await asyncio.open_connection(address.host, address.port)
        writer.write(b"POST /api/avatars HTTP/1.1\r\nHost: localhost\r\n"
                     b"Content-Type: multipart/form-data; boundary=partial\r\n"
                     b"Content-Length: 1000000\r\n\r\n"
                     b'--partial\r\nContent-Disposition: form-data; name="video"; filename="b.mp4"\r\n\r\n'
                     + b"x" * 32768)
        await writer.drain()
        async with asyncio.timeout(3):
            while not any(p.is_dir() for p in self.catalog.root.iterdir()):
                await asyncio.sleep(.01)
        writer.close()
        with contextlib.suppress(ConnectionResetError):
            await writer.wait_closed()
        async with asyncio.timeout(3):
            while any(p.is_dir() for p in self.catalog.root.iterdir()):
                await asyncio.sleep(.01)
        self.assertEqual(self.catalog.db.execute("SELECT count(*) FROM portraits").fetchone()[0], 1)

    async def test_restart_preserves_original_and_marks_interrupted_job(self):
        from avatarrt.adapters.avatar.library import Library
        original = self.catalog.active
        original_bytes = (self.root / "a.mp4").read_bytes()
        self.catalog.db.execute("UPDATE jobs SET state='running' WHERE portrait=?", (original,))
        (self.root / "a.mp4").write_bytes((self.root / "b.mp4").read_bytes())
        reopened = Library(self.catalog.root, self.engine, "ditto", self.root / "a.mp4")
        try:
            self.assertNotEqual(reopened.active, original)
            self.assertEqual(Path(reopened.row(original)["video"]).read_bytes(), original_bytes)
            self.assertEqual(reopened.job(original)["state"], "failed")
        finally:
            reopened.db.close()
