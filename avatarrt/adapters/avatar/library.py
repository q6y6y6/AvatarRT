"""Local portrait catalog owned by the model worker that prepares its artifacts."""
import asyncio
import hashlib
import logging
import re
import shutil
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import cv2
from aiohttp import web

from ..contracts import AVATAR_FPS, InvalidMedia
from .frames import encode_jpeg

logger = logging.getLogger(__name__)

MAX_BYTES = 128 * 1024 * 1024
PREPARATION_FAILED = "人物准备失败，请检查视频和模型后重试"
LOAD_FAILED = "人物素材可能损坏，已恢复原人物。请重试准备"
RESTARTED = "服务已重启，请重试"


def job_message(job):
    # An older worker sharing this database may have stored raw exceptions.
    if not job or job["state"] != "failed":
        return ""
    error = job["error"] or ""
    if error in (LOAD_FAILED, RESTARTED) or re.fullmatch(r"第 [0-9]+ 帧需要一张正脸，检测到 [0-9]+ 张", error):
        return error
    return PREPARATION_FAILED


def matches_edit_list(video, count):
    # OpenCV counts stored packets even when an MP4 edit list hides some of
    # them. Resolve discrepancies against the presentation timeline only.
    try:
        import av
    except ImportError as exc:
        raise ValueError("视频帧数不符，请导出完整的 25 fps 视频，或在人物服务安装 PyAV 后重试") from exc
    try:
        with av.open(str(video), format="mp4") as source:
            stream = source.streams.video[0]
            if not stream.duration or round(stream.duration * stream.time_base * AVATAR_FPS) != count:
                return False
            visible = 0
            for packet in source.demux(stream):
                if packet.is_corrupt:
                    return False
                if packet.size and not packet.is_discard:
                    visible += 1
            return visible == count
    except (av.FFmpegError, OSError, IndexError):
        return False


def preview(video, validate=False):
    cap = cv2.VideoCapture(str(video))
    try:
        ok, frame = cap.read()
        if not ok or abs(cap.get(cv2.CAP_PROP_FPS) - AVATAR_FPS) > .1:
            raise ValueError("请选择可解码的 25 fps 人物视频")
        height, width = frame.shape[:2]
        scale = min(320 / width, 480 / height)
        image = encode_jpeg(cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale)))))
        if validate:
            count = 1
            while True:
                if frame.shape[0] * frame.shape[1] > 3840 * 2160 or count > 1500:
                    raise ValueError("视频上限为 4K、60 秒")
                ok, frame = cap.read()
                if not ok:
                    break
                count += 1
            if count != round(cap.get(cv2.CAP_PROP_FRAME_COUNT)) and not matches_edit_list(video, count):
                raise ValueError("视频不完整")
        return image
    finally:
        cap.release()


async def json_object(request):
    try:
        data = await request.json()
    except (ValueError, RecursionError) as exc:
        raise web.HTTPBadRequest(text="需要 JSON 对象") from exc
    if not isinstance(data, dict):
        raise web.HTTPBadRequest(text="需要 JSON 对象")
    return data


def display_name(value):
    name = value.strip() if isinstance(value, str) else ""
    if not 0 < len(name) <= 80 or not name.isprintable():
        raise web.HTTPBadRequest(text="请填写 1 至 80 个可显示字符的人物名称")
    return name


def video_digest(video):
    with video.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


class Library:
    def __init__(self, root, engine, backend, video):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.engine = engine
        self.backend = backend
        self.active = video_digest(video)
        original = self.video_path(self.active)
        if not original.exists() or video_digest(original) != self.active:
            with TemporaryDirectory(dir=self.root) as tmp:
                copy = Path(tmp) / "original.mp4"
                shutil.copyfile(video, copy)
                copy.replace(original)
        image = preview(original)
        self.db = sqlite3.connect(self.root / "library.sqlite", isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS portraits(id TEXT PRIMARY KEY, name TEXT, video TEXT, preview BLOB);
            CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY, portrait TEXT, backend TEXT, version TEXT,
                state TEXT, error TEXT, UNIQUE(portrait,backend,version));
            CREATE TABLE IF NOT EXISTS selection(backend TEXT PRIMARY KEY, portrait TEXT);
            CREATE TABLE IF NOT EXISTS residents(backend TEXT PRIMARY KEY, original TEXT, active TEXT, loading TEXT);
        """)
        with self.changes():
            self.save_portrait(self.active, "默认人物", image)
            self.db.execute("UPDATE jobs SET state='failed',error=? WHERE backend=? AND state IN ('queued','running')",
                            (RESTARTED, backend))
            self.db.execute("INSERT INTO jobs VALUES(?,?,?,?,?,?) ON CONFLICT(portrait,backend,version) "
                            "DO UPDATE SET state='ready',error=''",
                            (uuid4().hex, self.active, backend, engine.version, "ready", ""))
            self.db.execute("INSERT OR REPLACE INTO residents VALUES(?,?,?,NULL)", (backend, self.active, self.active))
            # A different model version needs explicit preparation, never a rebuild on an incoming call.
            self.db.execute("DELETE FROM selection WHERE backend=? AND NOT EXISTS "
                            "(SELECT 1 FROM jobs WHERE portrait=selection.portrait AND backend=? "
                            "AND version=? AND state='ready')", (backend, backend, engine.version))
        self.session = asyncio.Condition()
        self.calls = set()
        self.tasks = set()
        self.progress = {}

    @contextmanager
    def changes(self):
        # Other backends can use the same catalog. Check and update under one short write transaction.
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            yield

    def video_path(self, key):
        return self.root / (key + ".mp4")

    def save_portrait(self, key, name, image):
        self.db.execute("INSERT INTO portraits VALUES(?,?,?,?) ON CONFLICT(id) DO UPDATE "
                        "SET video=excluded.video, preview=excluded.preview",
                        (key, name, str(self.video_path(key)), image))

    def protected(self):
        return {row[0] for row in self.db.execute("""
            SELECT original FROM residents UNION SELECT active FROM residents UNION SELECT loading FROM residents
            UNION SELECT portrait FROM selection UNION SELECT portrait FROM jobs WHERE state IN ('queued','running')
        """)}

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
        protected = self.protected()
        for row in self.db.execute("SELECT id,name FROM portraits ORDER BY rowid"):
            states = dict(self.db.execute("SELECT backend,state FROM jobs WHERE portrait=? ORDER BY rowid", (row["id"],)))
            job = self.job(row["id"])
            states[self.backend] = job["state"] if job else "unprepared"
            items.append(dict(row, deletable=row["id"] not in protected, backends=states, error=job_message(job),
                              progress=self.progress.get(job["id"]) if job else None,
                              preview=f"/api/avatars/{row['id']}/preview"))
        return web.json_response(dict(active=self.active, next=self.selected(), backend=self.backend, items=items))

    async def image(self, request):
        return web.Response(body=self.row(request.match_info["id"])["preview"], content_type="image/jpeg")

    async def upload(self, request):
        if request.content_type != "multipart/form-data":
            raise web.HTTPUnsupportedMediaType(text="请选择 MP4 文件")
        try:
            form = await request.multipart()
        except ValueError as exc:
            raise web.HTTPBadRequest(text="无效的上传表单") from exc
        name = None
        with TemporaryDirectory(dir=self.root) as tmp:
            video = Path(tmp) / "video.mp4"
            digest = hashlib.sha256()
            async for field in form:
                if field.name == "name" and name is None:
                    data = await field.read_chunk()
                    if len(data) > 320 or not field.at_eof():
                        raise web.HTTPBadRequest(text="人物名称过长")
                    try:
                        name = display_name(data.decode())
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
            if not video.is_file() or name is None:
                raise web.HTTPBadRequest(text="请填写人物名称并选择 MP4")
            with video.open("rb") as src:
                if src.read(12)[4:8] != b"ftyp":
                    raise web.HTTPBadRequest(text="请选择 MP4 文件")
            try:
                image = await asyncio.to_thread(preview, video, True)
            except ValueError as exc:
                raise web.HTTPBadRequest(text=str(exc)) from exc
            key = digest.hexdigest()
            path = self.video_path(key)
            with self.changes():
                total = sum(asset.stat().st_size for asset in self.root.glob("*.mp4") if asset != path)
                if total + video.stat().st_size > 2 * 1024**3:
                    raise web.HTTPInsufficientStorage(text="人物库原片已达到 2 GiB 上限")
                # Re-import repairs a missing or damaged copy without renaming the existing portrait.
                video.replace(path)
                self.save_portrait(key, name, image)
        return web.json_response(dict(id=key, name=self.row(key)["name"], preview=f"/api/avatars/{key}/preview"), status=201)

    async def rename(self, request):
        key = request.match_info["id"]
        name = display_name((await json_object(request)).get("name"))
        if not self.db.execute("UPDATE portraits SET name=? WHERE id=?", (name, key)).rowcount:
            raise web.HTTPNotFound(text="人物不存在")
        return web.json_response(dict(id=key, name=name))

    async def delete(self, request):
        key = request.match_info["id"]
        with self.changes():
            self.row(key)
            if key in self.protected():
                raise web.HTTPConflict(text="默认、使用中、已选或正在准备的人物无法删除")
            self.db.execute("DELETE FROM jobs WHERE portrait=?", (key,))
            self.db.execute("DELETE FROM portraits WHERE id=?", (key,))
            # Only remove the catalog's digest-named copy, never an external source or shared model cache.
            try:
                self.video_path(key).unlink(missing_ok=True)
            except OSError as exc:
                raise web.HTTPInternalServerError(text="无法删除原片，请检查人物库权限") from exc
        return web.json_response(dict(id=key))

    async def prepare(self, request):
        key = request.match_info["id"]
        if (await json_object(request)).get("backend") != self.backend:
            raise web.HTTPConflict(text="请先启动所选后端")
        with self.changes():
            self.row(key)
            job = self.job(key)
            if job and job["state"] != "failed":
                return web.json_response(dict(job=job["id"], state=job["state"]))
            token = uuid4().hex
            self.db.execute("INSERT OR REPLACE INTO jobs VALUES(?,?,?,?,?,?)",
                            (token, key, self.backend, self.engine.version, "queued", ""))
        task = asyncio.create_task(self.run_job(token, self.video_path(key), rebuild=job is not None))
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
                logger.warning("Portrait preparation failed (%s)", type(exc).__name__)
                reason = str(exc) if isinstance(exc, InvalidMedia) else PREPARATION_FAILED
                self.db.execute("UPDATE jobs SET state='failed',error=? WHERE id=?", (reason, token))
            else:
                self.db.execute("UPDATE jobs SET state='ready' WHERE id=?", (token,))
            finally:
                self.progress.pop(token, None)

        if self.backend == "wav2lip":
            async with self.preparation:
                await run()
        else:
            async with self.session:
                await self.session.wait_for(lambda: not self.calls)
                async with self.preparation:
                    await run()

    async def status(self, request):
        job = self.db.execute("SELECT state,error FROM jobs WHERE id=?", (request.match_info["id"],)).fetchone()
        if not job:
            raise web.HTTPNotFound()
        return web.json_response(dict(job, error=job_message(job), progress=self.progress.get(request.match_info["id"])))

    async def choose(self, request):
        key = (await json_object(request)).get("id")
        if not isinstance(key, str):
            raise web.HTTPBadRequest(text="需要人物 ID")
        with self.changes():
            job = self.job(key)
            if not job or job["state"] != "ready":
                raise web.HTTPConflict(text="请先完成人物准备")
            self.db.execute("INSERT OR REPLACE INTO selection VALUES(?,?)", (self.backend, key))
        return web.json_response(dict(next=key, effective="next_session"))

    def check_available(self):
        if self.backend != "wav2lip" and self.tasks:
            raise web.HTTPServiceUnavailable(text="正在准备人物，请稍后重试")

    async def lease(self, request):
        # Exclusive preparation owns the condition for the duration of GPU work.
        self.check_available()
        ws = web.WebSocketResponse(heartbeat=20)
        async with self.session:
            self.check_available()
            selected = self.selected()
            if self.calls and selected != self.active:
                raise web.HTTPConflict(text="已有通话正在使用当前人物，请待通话结束后再切换")
            error = ""
            if selected != self.active:
                # A later choice may replace selection while this load is still running.
                self.db.execute("UPDATE residents SET loading=? WHERE backend=?", (selected, self.backend))
                try:
                    self.row(selected)
                    video = self.video_path(selected)
                    async with self.preparation:
                        load = getattr(self.engine, "load_portrait", self.engine.prepare_portrait)
                        loading = asyncio.create_task(asyncio.to_thread(load, video))
                        try:
                            portrait = await asyncio.shield(loading)
                        except asyncio.CancelledError:
                            # Let the model finish using the cache before releasing the preparation lock.
                            await loading
                            raise
                    self.engine.apply_portrait(portrait)
                except Exception as exc:
                    logger.warning("Portrait load failed (%s)", type(exc).__name__)
                    error = LOAD_FAILED
                    self.db.execute("UPDATE jobs SET state='failed',error=? WHERE portrait=? AND backend=? AND version=?", (error, selected, self.backend, self.engine.version))
                    self.db.execute("UPDATE selection SET portrait=? WHERE backend=? AND portrait=?",
                                    (self.active, self.backend, selected))
                else:
                    self.active = selected
                finally:
                    self.db.execute("UPDATE residents SET loading=NULL,active=? WHERE backend=?",
                                    (self.active, self.backend))
            # Multiple calls can share one immutable selection. Only the final
            # departure may unblock an exclusive portrait change or preparation.
            await ws.prepare(request)
            self.calls.add(ws)
        try:
            await ws.send_json(dict(active=self.active, name=self.row(self.active)["name"], error=error))
            async for _ in ws:
                break
        finally:
            self.calls.discard(ws)
            if not self.calls:
                async with self.session:
                    self.session.notify_all()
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
        app.router.add_patch("/api/avatars/{id:[0-9a-f]{64}}", self.rename)
        app.router.add_delete("/api/avatars/{id:[0-9a-f]{64}}", self.delete)
        app.router.add_get("/api/avatars/{id}/preview", self.image)
        app.router.add_post("/api/avatars/{id}/prepare", self.prepare)
        app.router.add_get("/api/avatar-jobs/{id}", self.status)
        app.router.add_get("/portrait-session", self.lease)
        async def shutdown(_):
            await asyncio.gather(*(ws.close(code=1001) for ws in tuple(self.calls)), return_exceptions=True)

        async def close(_):
            await asyncio.gather(*self.tasks)
            self.db.execute("UPDATE residents SET active=NULL,loading=NULL WHERE backend=?", (self.backend,))
            self.db.close()
        app.on_shutdown.append(shutdown)
        app.on_cleanup.append(close)
