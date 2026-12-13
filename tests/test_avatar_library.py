import asyncio
import contextlib
import threading
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, skipUnless
from unittest.mock import Mock, patch
from importlib.util import find_spec

from aiohttp import FormData, WSServerHandshakeError, web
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

    async def upload(self, data, *, client=None):
        form = FormData()
        form.add_field("name", "人物 B")
        form.add_field("video", data, filename="example.mp4", content_type="video/mp4")
        return await (client or self.client).post("/api/avatars", data=form)

    @skipUnless(find_spec("av"), "requires PyAV to check the MP4 presentation timeline")
    async def test_edited_mp4_accepts_only_the_declared_visible_frames(self):
        import struct

        import av
        import numpy as np
        from avatarrt.adapters.avatar.library import preview

        path = self.root / "edited.mp4"
        with av.open(str(path), "w", options={"use_editlist": "1"}) as dst:
            stream = dst.add_stream("mpeg4", rate=25)
            stream.width = stream.height = 64
            for shade in range(0, 160, 40):
                frame = av.VideoFrame.from_ndarray(np.full((64, 64, 3), shade, np.uint8), format="bgr24")
                dst.mux(stream.encode(frame))
            dst.mux(stream.encode())
        with av.open(str(path)) as src:
            packets = [p for p in src.demux(video=0) if p.size]
        # Change only the edit-list duration from four visible frames to three.
        data = bytearray(path.read_bytes())
        clock, = struct.unpack_from(">I", data, data.index(b"mvhd") + 16)
        struct.pack_into(">I", data, data.index(b"elst") + 12, round(3 * clock / 25))
        path.write_bytes(data)
        self.assertTrue(preview(path, validate=True).startswith(b"\xff\xd8"))
        # Damage the third (visible) packet without changing any container counts.
        packet = packets[2]
        data[packet.pos:packet.pos + packet.size] = bytes(packet.size)
        path.write_bytes(data)
        with self.assertRaisesRegex(ValueError, "不完整"):
            preview(path, validate=True)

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

    async def test_shared_portrait_does_not_switch_under_a_call(self):

        key = (await (await self.upload((self.root / "b.mp4").read_bytes())).json())["id"]
        await self.client.post(f"/api/avatars/{key}/prepare", json={"backend": "ditto"})
        await asyncio.gather(*self.catalog.tasks)
        original = self.catalog.active
        async with self.client.ws_connect("/portrait-session") as first:
            self.assertEqual((await first.receive_json(timeout=2))["active"], original)
            async with self.client.ws_connect("/portrait-session") as second:
                self.assertEqual((await second.receive_json(timeout=2))["active"], original)
                self.assertEqual((await self.client.put("/api/avatars/next", json={"id": key})).status, 200)
            with self.assertRaises(WSServerHandshakeError) as exc:
                await self.client.ws_connect("/portrait-session")
            self.assertEqual(exc.exception.status, 409)
            self.assertEqual(self.catalog.active, original)
        async with self.client.ws_connect("/portrait-session") as next_call:
            self.assertEqual((await next_call.receive_json(timeout=2))["active"], key)

    async def test_exclusive_prepare_waits_for_last_call(self):
        key = (await (await self.upload((self.root / "b.mp4").read_bytes())).json())["id"]
        async with self.client.ws_connect("/portrait-session") as first:
            await first.receive_json(timeout=2)
            async with self.client.ws_connect("/portrait-session") as second:
                await second.receive_json(timeout=2)
                await self.client.post(f"/api/avatars/{key}/prepare", json={"backend": "ditto"})
            self.assertEqual(self.catalog.job(key)["state"], "queued")
        await asyncio.wait_for(asyncio.gather(*self.catalog.tasks), timeout=2)
        self.assertEqual(self.catalog.job(key)["state"], "ready")

    async def test_failed_load_does_not_overwrite_a_later_selection(self):
        old = self.catalog.active
        for key in ("b" * 64, "c" * 64):
            self.catalog.db.execute("INSERT INTO portraits VALUES(?,?,?,?)", (key, key[0], "test.mp4", b"image"))
            self.catalog.db.execute("INSERT INTO jobs VALUES(?,?,?,?,?,?)", (key[:32], key, "ditto", "1", "ready", ""))
        entered, release = threading.Event(), threading.Event()

        def failed_load(_):
            entered.set()
            release.wait(3)
            raise OSError("/private/test.mp4")

        self.engine.prepare_portrait = failed_load
        await self.client.put("/api/avatars/next", json={"id": "b" * 64})
        first = asyncio.create_task(self.client.ws_connect("/portrait-session"))
        try:
            self.assertTrue(await asyncio.to_thread(entered.wait, 2))
            await self.client.put("/api/avatars/next", json={"id": "c" * 64})
        finally:
            release.set()
        ws = await asyncio.wait_for(first, 2)
        self.assertEqual((await ws.receive_json(timeout=2))["active"], old)
        await ws.close()
        listing = await (await self.client.get("/api/avatars")).json()
        self.assertEqual(listing["next"], "c" * 64)
        self.assertNotIn("private", str(listing))

    async def test_exclusive_preparation_refuses_new_calls_and_sanitizes_job_errors(self):
        key = (await (await self.upload((self.root / "b.mp4").read_bytes())).json())["id"]
        entered, release = threading.Event(), threading.Event()

        def failed_prepare(_, **kwargs):
            entered.set()
            release.wait(3)
            raise RuntimeError("/private/model")

        self.engine.prepare_portrait = failed_prepare
        job = await self.client.post(f"/api/avatars/{key}/prepare", json={"backend": "ditto"})
        token = (await job.json())["job"]
        try:
            self.assertTrue(await asyncio.to_thread(entered.wait, 2))
            with self.assertRaises(WSServerHandshakeError) as error:
                await asyncio.wait_for(self.client.ws_connect("/portrait-session"), 1)
            self.assertEqual(error.exception.status, 503)
        finally:
            release.set()
        await asyncio.gather(*self.catalog.tasks)
        result = await (await self.client.get(f"/api/avatar-jobs/{token}")).json()
        self.assertEqual(result["state"], "failed")
        self.assertNotIn("private", result["error"])

    async def test_legacy_errors_are_hidden_but_face_detection_feedback_survives(self):
        key = (await (await self.upload((self.root / "b.mp4").read_bytes())).json())["id"]
        db = self.catalog.db
        db.execute("INSERT INTO jobs VALUES(?,?,?,?,?,?)", ("legacy", key, "ditto", "1", "failed", "/private/file"))
        job = await (await self.client.get("/api/avatar-jobs/legacy")).json()
        self.assertIn("重试", job["error"])
        self.assertNotIn("private", str(job))
        self.assertNotIn("private", await (await self.client.get("/api/avatars")).text())
        message = "第 2 帧需要一张正脸，检测到 0 张"
        db.execute("UPDATE jobs SET error=? WHERE id='legacy'", (message,))
        self.assertEqual((await (await self.client.get("/api/avatar-jobs/legacy")).json())["error"], message)

    async def test_gateway_management_preserves_names_and_protects_guest_mode(self):
        from avatarrt.__main__ import create_app

        url = str(self.client.make_url("/")).rstrip("/")

        async def gateway(library):
            app = create_app(Mock(), Mock(), avatar_url=url, llm_url=url + "/chat",
                             tts_url=url + "/tts", tts_model="test", tts_voice="test", library=library)
            client = TestClient(TestServer(app))
            await client.start_server()
            self.addAsyncCleanup(client.close)
            return client

        data = (self.root / "b.mp4").read_bytes()
        key = (await (await self.upload(data)).json())["id"]
        path = "/api/avatars/" + key
        owner, guest = await gateway(True), await gateway(False)
        for method in ("PATCH", "DELETE"):
            for client in (owner, self.client):
                response = await client.request(method, path, headers={"Origin": "https://other.invalid"})
                self.assertEqual(response.status, 403)
            self.assertEqual((await guest.request(method, path)).status, 404)

        for invalid in ("", "  ", "a" * 81, 4, "a\nb"):
            self.assertEqual((await owner.patch(path, json={"name": invalid})).status, 400)
        response = await owner.patch(path, json={"name": "  新名称  "})
        self.assertEqual(await response.json(), dict(id=key, name="新名称"))
        copied = self.catalog.root / (key + ".mp4")
        copied.unlink()
        duplicate = await (await self.upload(data)).json()
        self.assertEqual(duplicate["name"], "新名称")
        self.assertEqual(copied.read_bytes(), data)
        old = self.catalog.active
        self.assertEqual((await owner.delete("/api/avatars/" + old)).status, 409)
        self.assertEqual((await owner.delete(path)).status, 200)
        self.assertFalse(copied.exists())
        self.assertEqual((self.root / "b.mp4").read_bytes(), data)
        self.assertEqual((await owner.get(path + "/preview")).status, 404)
        self.assertEqual((await owner.delete(path)).status, 404)
        self.assertEqual((await owner.patch(path, json={"name": "已删除"})).status, 404)

    async def test_delete_rechecks_other_backend_during_load_and_call(self):
        from avatarrt.adapters.avatar.library import Library

        other = Library(self.catalog.root, self.engine, "wav2lip", self.root / "a.mp4")
        app = web.Application()
        other.install(app)
        async with TestClient(TestServer(app)) as admin:
            old = self.catalog.active
            key = (await (await self.upload((self.root / "b.mp4").read_bytes())).json())["id"]
            path = "/api/avatars/" + key
            async with self.client.ws_connect("/portrait-session") as first:
                await first.receive_json()
                job = await self.client.post(path + "/prepare", json={"backend": "ditto"})
                token = (await job.json())["job"]
                self.assertEqual((await admin.delete(path)).status, 409)
            await asyncio.gather(*self.catalog.tasks)
            await self.client.put("/api/avatars/next", json={"id": key})
            self.assertEqual((await admin.delete(path)).status, 409)

            entered, release = threading.Event(), threading.Event()

            def load(path):
                entered.set()
                release.wait(3)
                return path

            self.engine.prepare_portrait = load
            connecting = asyncio.create_task(self.client.ws_connect("/portrait-session"))
            try:
                self.assertTrue(await asyncio.to_thread(entered.wait, 2))
                await self.client.put("/api/avatars/next", json={"id": old})
                self.assertEqual((await admin.delete(path)).status, 409)
            finally:
                release.set()
            ws = await asyncio.wait_for(connecting, 2)
            self.assertEqual((await ws.receive_json())["active"], key)
            self.assertEqual((await admin.delete(path)).status, 409)
            await ws.close()
            async with self.client.ws_connect("/portrait-session") as next_call:
                self.assertEqual((await next_call.receive_json())["active"], old)
                self.assertEqual((await admin.delete(path)).status, 200)
            self.assertEqual((await self.client.get("/api/avatar-jobs/" + token)).status, 404)
            self.assertIsNone(self.catalog.job(key))

    async def test_restart_retains_selection_only_for_prepared_model_version(self):
        from avatarrt.adapters.avatar.library import Library

        key = (await (await self.upload((self.root / "b.mp4").read_bytes())).json())["id"]
        path = "/api/avatars/" + key
        await self.client.patch(path, json={"name": "专属人物"})
        await self.client.post(path + "/prepare", json={"backend": "ditto"})
        await asyncio.gather(*self.catalog.tasks)
        await self.client.put("/api/avatars/next", json={"id": key})
        original = self.catalog.active
        await self.client.close()
        default = self.catalog.root / (original + ".mp4")
        default.write_bytes(b"broken copy")
        for version, expected in (("1", key), ("2", original)):
            self.engine.version = version
            reopened = Library(self.catalog.root, self.engine, "ditto", self.root / "a.mp4")
            app = web.Application()
            reopened.install(app)
            async with TestClient(TestServer(app)) as client:
                self.assertEqual(default.read_bytes(), (self.root / "a.mp4").read_bytes())
                self.assertEqual(reopened.row(key)["name"], "专属人物")
                self.assertEqual(reopened.selected(), expected)
                async with client.ws_connect("/portrait-session") as ws:
                    self.assertEqual((await ws.receive_json())["active"], expected)
                if version == "2":
                    self.assertIsNone(reopened.job(key))
                    self.assertEqual((await client.put("/api/avatars/next", json={"id": key})).status, 409)

    async def test_delete_rolls_back_if_owned_file_cannot_be_removed(self):
        key = (await (await self.upload((self.root / "b.mp4").read_bytes())).json())["id"]
        path = "/api/avatars/" + key
        await self.client.post(path + "/prepare", json={"backend": "ditto"})
        await asyncio.gather(*self.catalog.tasks)
        with patch.object(Path, "unlink", side_effect=PermissionError("/private/root")):
            response = await self.client.delete(path)
            self.assertEqual(response.status, 500)
            self.assertNotIn("private", await response.text())
        self.assertEqual(self.catalog.job(key)["state"], "ready")
        self.assertEqual((await self.client.get(path + "/preview")).status, 200)
        self.assertTrue((self.catalog.root / (key + ".mp4")).exists())

    @skipUnless(find_spec("torch"), "requires the renderer environment")
    def test_incoming_call_cache_read_never_starts_preparation(self):
        from avatarrt.adapters.avatar.ditto.renderer import Ditto
        from avatarrt.adapters.avatar.musetalk.renderer import MuseTalk
        from avatarrt.adapters.avatar.wav2lip.renderer import Wav2LipRenderer

        for cls in (Ditto, MuseTalk, Wav2LipRenderer):
            with self.subTest(backend=cls.__name__):
                model = cls.__new__(cls)
                model.cache, model.version = self.root / "missing", "version"
                with self.assertRaises(FileNotFoundError):
                    model.load_portrait(self.root / "a.mp4")
                self.assertFalse(model.cache.exists())

    @skipUnless(find_spec("torch"), "requires the renderer environment")
    async def test_missing_cache_falls_back_then_rebuilds_only_on_retry(self):
        from avatarrt.adapters.avatar.library import Library
        from avatarrt.adapters.avatar.wav2lip import renderer

        model = renderer.Wav2LipRenderer.__new__(renderer.Wav2LipRenderer)
        model.cache, model.version, model.detector_weights = self.root / "cache", "test", None
        original = self.root / "a.mp4"
        other = self.root / "b.mp4"
        with patch.object(renderer, "SFDDetector") as detector, \
                patch.object(renderer, "detect_faces", return_value=[[0, 0, 32, 32]]):
            model.apply_portrait(model.prepare_portrait(original))
            catalog = Library(self.root / "wav2lip", model, "wav2lip", original)
            app = web.Application()
            catalog.install(app)
            async with TestClient(TestServer(app)) as client:
                key = (await (await self.upload(other.read_bytes(), client=client)).json())["id"]
                url = f"/api/avatars/{key}/prepare"
                await client.post(url, json={"backend": "wav2lip"})
                await asyncio.gather(*catalog.tasks)
                await client.put("/api/avatars/next", json={"id": key})
                model.portrait_directory(other).rename(self.root / "moved")
                detector.reset_mock()
                async with client.ws_connect("/portrait-session") as ws:
                    event = await ws.receive_json()
                    self.assertEqual(event["active"], self.catalog.active)
                    self.assertIn("重试", event["error"])
                detector.assert_not_called()
                self.assertEqual(catalog.job(key)["state"], "failed")
                self.assertEqual((await client.post(url, json={"backend": "wav2lip"})).status, 202)
                await asyncio.gather(*catalog.tasks)
                await client.put("/api/avatars/next", json={"id": key})
                async with client.ws_connect("/portrait-session") as ws:
                    self.assertEqual((await ws.receive_json())["active"], key)
                detector.assert_called_once()
