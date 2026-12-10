"""Local portrait catalog owned by the model worker that prepares its artifacts."""
import asyncio
import hashlib
import json
import shutil
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import cv2
from aiohttp import web

from .frames import encode_jpeg

MAX_BYTES = 128 * 1024 * 1024


def preview(video, validate=False):
    cap = cv2.VideoCapture(str(video))
    try:
        ok, frame = cap.read()
        if not ok or abs(cap.get(cv2.CAP_PROP_FPS) - 25) > .1:
            raise ValueError("请选择可解码的 25 fps 人物视频")
        height, width = frame.shape[:2]
        image = encode_jpeg(cv2.resize(frame, (320, max(1, round(320 * height / width)))))
        if validate:
            count = 1
            while True:
                if frame.shape[0] * frame.shape[1] > 3840 * 2160 or count > 1500:
                    raise ValueError("视频上限为 4K、60 秒")
                ok, frame = cap.read()
                if not ok:
                    break
                count += 1
            if count != round(cap.get(cv2.CAP_PROP_FRAME_COUNT)):
                raise ValueError("视频不完整")
        return image
    finally:
        cap.release()


async def json_object(request):
    try:
        data = await request.json()
    except (json.JSONDecodeError, UnicodeError) as exc:
        raise web.HTTPBadRequest(text="需要 JSON 对象") from exc
    if not isinstance(data, dict):
        raise web.HTTPBadRequest(text="需要 JSON 对象")
    return data


class Library:
    def __init__(self, root, engine, backend, video):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.engine = engine
        self.backend = backend
        self.db = sqlite3.connect(self.root / "library.sqlite", isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS portraits(id TEXT PRIMARY KEY, name TEXT, video TEXT, preview BLOB);
            CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY, portrait TEXT, backend TEXT, version TEXT,
                state TEXT, error TEXT, UNIQUE(portrait,backend,version));
            CREATE TABLE IF NOT EXISTS selection(backend TEXT PRIMARY KEY, portrait TEXT);
        """)
        with video.open("rb") as source:
            self.active = hashlib.file_digest(source, "sha256").hexdigest()
        original = self.root / (self.active + ".mp4")
        if not original.exists():
            with TemporaryDirectory(dir=self.root) as tmp:
                copy = Path(tmp) / "original.mp4"
                shutil.copyfile(video, copy)
                copy.replace(original)
        self.db.execute("INSERT INTO portraits VALUES(?,?,?,?) ON CONFLICT(id) DO UPDATE SET video=excluded.video",
                        (self.active, video.stem, str(original), preview(original)))
        self.db.execute("UPDATE jobs SET state='failed',error='服务已重启，请重试' WHERE backend=? AND state IN ('queued','running')", (backend,))
        self.db.execute("INSERT INTO jobs VALUES(?,?,?,?,?,?) ON CONFLICT(portrait,backend,version) "
                        "DO UPDATE SET state='ready',error=''",
                        (uuid4().hex, self.active, backend, engine.version, "ready", ""))
        self.session = asyncio.Lock()
        self.tasks = set()
        self.progress = {}

    def row(self, avatar):
        row = self.db.execute("SELECT * FROM portraits WHERE id=?", (avatar,)).fetchone()
        if row is None:
            raise web.HTTPNotFound(text="人物不存在")
        return row

    def job(self, avatar):
        return self.db.execute("SELECT * FROM jobs WHERE portrait=? AND backend=? AND version=?",
                               (avatar, self.backend, self.engine.version)).fetchone()

    def selected(self):
        row = self.db.execute("SELECT portrait FROM selection WHERE backend=?", (self.backend,)).fetchone()
        return row[0] if row else self.active

    async def listing(self, request):
        items = []
        for row in self.db.execute("SELECT id,name FROM portraits ORDER BY rowid"):
            states = dict(self.db.execute("SELECT backend,state FROM jobs WHERE portrait=? ORDER BY rowid", (row["id"],)))
            job = self.job(row["id"])
            states[self.backend] = job["state"] if job else "unprepared"
            items.append(dict(row, backends=states, error=job["error"] if job else "",
                              progress=self.progress.get(job["id"]) if job else None,
                              preview=f"/api/avatars/{row['id']}/preview"))
        return web.json_response(dict(active=self.active, next=self.selected(), backend=self.backend, items=items))

    async def image(self, request):
        return web.Response(body=self.row(request.match_info["id"])["preview"], content_type="image/jpeg")

    async def upload(self, request):
        if request.content_type != "multipart/form-data":
            raise web.HTTPUnsupportedMediaType(text="请选择 MP4 文件")
        form = await request.multipart()
        name = ""
        with TemporaryDirectory(dir=self.root) as tmp:
            video = Path(tmp) / "video.mp4"
            digest = hashlib.sha256()
            async for field in form:
                if field.name == "name":
                    data = await field.read_chunk()
                    if len(data) > 320 or not field.at_eof():
                        raise web.HTTPBadRequest(text="人物名称过长")
                    try:
                        name = data.decode().strip()
                    except UnicodeError as exc:
                        raise web.HTTPBadRequest(text="人物名称需要 UTF-8") from exc
                elif field.name == "video" and not video.exists():
                    with video.open("wb") as dest:
                        while block := await field.read_chunk():
                            if dest.tell() + len(block) > MAX_BYTES:
                                raise web.HTTPBadRequest(text="视频上限为 128 MiB")
                            dest.write(block)
                            digest.update(block)
                else:
                    raise web.HTTPBadRequest(text="请选择一份 MP4 和一个名称")
            if not video.is_file() or not 0 < len(name) <= 80:
                raise web.HTTPBadRequest(text="请填写人物名称并选择 MP4")
            with video.open("rb") as src:
                if src.read(12)[4:8] != b"ftyp":
                    raise web.HTTPBadRequest(text="请选择 MP4 文件")
            try:
                image = await asyncio.to_thread(preview, video, True)
            except ValueError as exc:
                raise web.HTTPBadRequest(text=str(exc)) from exc
            key = digest.hexdigest()
            if not self.db.execute("SELECT 1 FROM portraits WHERE id=?", (key,)).fetchone():
                path = self.root / (key + ".mp4")
                total = sum(asset.stat().st_size for asset in self.root.glob("*.mp4"))
                if total + video.stat().st_size > 2 * 1024**3:
                    raise web.HTTPInsufficientStorage(text="人物库原片已达到 2 GiB 上限")
                video.replace(path)
                self.db.execute("INSERT INTO portraits VALUES(?,?,?,?)", (key, name, str(path), image))
        return web.json_response(dict(id=key, name=self.row(key)["name"], preview=f"/api/avatars/{key}/preview"), status=201)

    async def prepare(self, request):
        key = request.match_info["id"]
        row = self.row(key)
        if (await json_object(request)).get("backend") != self.backend:
            raise web.HTTPConflict(text="请先启动所选后端")
        job = self.job(key)
        if job and job["state"] != "failed":
            return web.json_response(dict(job=job["id"], state=job["state"]))
        token = uuid4().hex
        self.db.execute("INSERT OR REPLACE INTO jobs VALUES(?,?,?,?,?,?)",
                        (token, key, self.backend, self.engine.version, "queued", ""))
        task = asyncio.create_task(self.run_job(token, Path(row["video"]), rebuild=job is not None))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return web.json_response(dict(job=token, state="queued"), status=202)

    async def run_job(self, token, video, *, rebuild):
        async def run():
            self.db.execute("UPDATE jobs SET state='running' WHERE id=?", (token,))
            try:
                loop = asyncio.get_running_loop()

                def progress(stage, done, total):
                    loop.call_soon_threadsafe(self.progress.__setitem__, token,
                                              dict(stage=stage, done=done, total=total))

                await asyncio.to_thread(self.engine.prepare_portrait, video, rebuild=rebuild, progress=progress)
            except Exception as exc:
                self.db.execute("UPDATE jobs SET state='failed',error=? WHERE id=?", (str(exc), token))
            else:
                self.db.execute("UPDATE jobs SET state='ready' WHERE id=?", (token,))
            finally:
                self.progress.pop(token, None)

        if self.backend == "wav2lip":
            async with self.preparation:
                await run()
        else:
            async with self.session, self.preparation:
                await run()

    async def status(self, request):
        job = self.db.execute("SELECT state,error FROM jobs WHERE id=?", (request.match_info["id"],)).fetchone()
        if not job:
            raise web.HTTPNotFound()
        return web.json_response(dict(job, progress=self.progress.get(request.match_info["id"])))

    async def choose(self, request):
        key = (await json_object(request)).get("id")
        if not isinstance(key, str):
            raise web.HTTPBadRequest(text="需要人物 ID")
        job = self.job(key)
        if not job or job["state"] != "ready":
            raise web.HTTPConflict(text="请先完成人物准备")
        self.db.execute("INSERT OR REPLACE INTO selection VALUES(?,?)", (self.backend, key))
        return web.json_response(dict(next=key, effective="next_session"))

    async def lease(self, request):
        ws = web.WebSocketResponse(heartbeat=20)
        await ws.prepare(request)
        async with self.session:
            selected = self.selected()
            error = ""
            if selected != self.active:
                try:
                    row = self.row(selected)
                    async with self.preparation:
                        loading = asyncio.create_task(asyncio.to_thread(self.engine.prepare_portrait, Path(row["video"])))
                        try:
                            portrait = await asyncio.shield(loading)
                        except asyncio.CancelledError:
                            # Let the model finish using the cache before releasing the preparation lock.
                            await loading
                            raise
                    self.engine.apply_portrait(portrait)
                except Exception as exc:
                    error = f"人物加载失败，继续使用原人物：{exc}"
                    self.db.execute("UPDATE jobs SET state='failed',error=? WHERE portrait=? AND backend=? AND version=?", (error, selected, self.backend, self.engine.version))
                    self.db.execute("INSERT OR REPLACE INTO selection VALUES(?,?)", (self.backend, self.active))
                else:
                    self.active = selected
            await ws.send_json(dict(active=self.active, name=self.row(self.active)["name"], error=error))
            async for _ in ws:
                break
        return ws

    def install(self, app):
        @web.middleware
        async def same_origin(request, handler):
            origin = request.headers.get("Origin")
            if origin and origin != f"{request.scheme}://{request.host}":
                raise web.HTTPForbidden()
            return await handler(request)

        app.middlewares.append(same_origin)
        self.preparation = asyncio.Lock()
        app.router.add_get("/api/avatars", self.listing)
        app.router.add_post("/api/avatars", self.upload)
        app.router.add_put("/api/avatars/next", self.choose)
        app.router.add_get("/api/avatars/{id}/preview", self.image)
        app.router.add_post("/api/avatars/{id}/prepare", self.prepare)
        app.router.add_get("/api/avatar-jobs/{id}", self.status)
        app.router.add_get("/portrait-session", self.lease)
        async def close(_):
            await asyncio.gather(*self.tasks)
            self.db.close()
        app.on_cleanup.append(close)
