import argparse
import asyncio
import json
from collections.abc import Callable
from contextlib import AsyncExitStack
from functools import partial
from pathlib import Path
from urllib.parse import urlsplit

from aiohttp import ClientError, ClientSession, ClientTimeout, WSServerHandshakeError, WSMsgType, web

from .adapters import Recognizer, VoiceActivityDetector
from .adapters.asr.paraformer import Paraformer
from .adapters.asr.sensevoice import SenseVoice
from .adapters.avatar.http_avatar import HTTPAvatar, StreamingHTTPAvatar
from .adapters.dialogue.http_dialogue import HTTPDialogue
from .adapters.tts.http_speech import HTTPSpeech
from .adapters.vad.sherpa import WINDOW_SIZES, SherpaVAD, validate_vad_model
from .session import Session
from .voice_input import VoiceInput

ASSETS = Path(__file__).with_name("web")
HTTP_DIALOGUE = web.AppKey("http_dialogue", HTTPDialogue)
HTTP_SPEECH = web.AppKey("http_speech", HTTPSpeech)
HTTP_AVATAR = web.AppKey("http_avatar", HTTPAvatar)
RECOGNIZERS = {"sensevoice": SenseVoice, "paraformer": Paraformer}
DEFAULT_LLM_URL = "http://127.0.0.1:19190/v1/chat/completions"


def create_app(recognizer: Recognizer, detector_factory: Callable[[], VoiceActivityDetector], *,
               llm_url=DEFAULT_LLM_URL, llm_model="default_model", tts_url, tts_model, tts_voice,
               avatar_url, avatar_input="phrase", tts_format="wav", early_clause=False, buffer_ms=320):
    async def index(request):
        if buffer_ms != 320 and "buffer_ms" not in request.query:
            raise web.HTTPFound(location=str(request.rel_url.update_query(buffer_ms=buffer_ms)))
        return web.FileResponse(ASSETS / "index.html")

    async def avatar_poster(request):
        try:
            index = int(request.query.get("frame", "0"))
            if index < 0:
                raise ValueError
        except ValueError:
            raise web.HTTPBadRequest(text="无效的待机帧")
        try:
            poster, count, fps = await request.app[HTTP_AVATAR].idle_frame(index)
        except (ClientError, TimeoutError, ValueError) as exc:
            raise web.HTTPBadGateway(text="人物待机画面暂不可用") from exc
        return web.Response(body=poster, content_type="image/jpeg",
                            headers={"Cache-Control": "no-store", "X-Avatar-Frames": str(count),
                                     "X-Avatar-Fps": str(fps)})

    async def connect(request):
        origin = request.headers.get("Origin")
        if origin and origin != f"{request.scheme}://{request.host}":
            raise web.HTTPForbidden()
        async with AsyncExitStack() as stack:
            try:
                lease = await stack.enter_async_context(client.ws_connect(avatar_url.rstrip("/") + "/portrait-session"))
            except WSServerHandshakeError as exc:
                if exc.status != 404:
                    raise web.HTTPBadGateway(text="人物服务连接失败") from exc
                current = None
            else:
                current = await lease.receive_json()
            ws = web.WebSocketResponse(max_msg_size=8192, heartbeat=30)
            await ws.prepare(request)
            if request.query.get("portrait") == "1":
                await ws.send_json(dict(type="portrait", portrait=current))
            if current is None:
                return await conversation(request, ws)

            async def watch_worker():
                async for _ in lease:
                    pass
                await ws.close(code=1011, message=b"Avatar worker disconnected")

            watcher = asyncio.create_task(watch_worker())
            try:
                return await conversation(request, ws)
            finally:
                watcher.cancel()
                await asyncio.gather(watcher, return_exceptions=True)

    async def conversation(request, ws):
        session = Session(request.app[HTTP_DIALOGUE], request.app[HTTP_SPEECH],
                          request.app[HTTP_AVATAR], ws.send_json)

        def interrupt_answer():
            turn = session.active
            if turn is not None:
                session.interrupt(turn)
            return turn

        voice = VoiceInput(recognizer, detector_factory, ws.send_json, interrupt_answer)
        try:
            async for msg in ws:
                try:
                    if msg.type == WSMsgType.BINARY:
                        await voice.receive(msg.data)
                        continue
                    if msg.type != WSMsgType.TEXT:
                        break
                    data = json.loads(msg.data)
                    if not isinstance(data, dict):
                        raise ValueError("无效请求")
                    command = data.get("type")
                    if command in ("voice_start", "voice_stop"):
                        capture = data.get("capture")
                        if type(capture) is not int or capture <= 0:
                            raise ValueError("无效收音编号")
                        if command == "voice_start":
                            await voice.start(capture)
                        elif capture == voice.capture:
                            voice.stop()
                        continue
                    if type(data.get("turn")) is not int:
                        raise ValueError("无效轮次")
                    turn = data["turn"]
                    if command == "ask":
                        start_frame = data.get("start_frame")
                        if start_frame is not None and (type(start_frame) is not int
                                                        or not 0 <= start_frame <= 2**32):
                            raise ValueError("无效的人物起始帧")
                        voice_ref = data.get("voice")
                        if voice_ref is None:
                            question = data.get("text")
                            if not isinstance(question, str) or len(question) > 300:
                                raise ValueError("问题限 300 字")
                            session.start(turn, question, start_frame=start_frame)
                            voice.supersede_with_text(turn)
                        else:
                            if not isinstance(voice_ref, dict):
                                raise ValueError("无效语音请求")
                            question = voice.take_transcript(voice_ref.get("capture"),
                                                             voice_ref.get("revision"))
                            if question is None:
                                await ws.send_json(dict(type="error", turn=turn, text="这段语音已过期"))
                                continue
                            session.start(turn, question, start_frame=start_frame)
                    elif command == "stop":
                        session.interrupt(turn)
                    elif command == "played":
                        session.played(turn)
                    elif command == "media_progress":
                        offset = data.get("offset")
                        if type(offset) is not int:
                            raise ValueError("无效播放位置")
                        session.media_progress(turn, offset)
                    else:
                        raise ValueError("未知指令")
                except ValueError:
                    await ws.close(code=1008, message=b"Invalid request")
                    break
        finally:
            voice.stop()
            await session.close()
        return ws

    async def library(request):
        origin = request.headers.get("Origin")
        if origin and origin != f"{request.scheme}://{request.host}":
            raise web.HTTPForbidden()
        async with client.request(request.method, avatar_url.rstrip("/") + request.path,
                                  headers={"Content-Type": request.headers.get("Content-Type", "application/octet-stream")},
                                  data=request.content if request.can_read_body else None,
                                  allow_redirects=False) as response:
            return web.Response(status=response.status, body=await response.read(),
                                content_type=response.content_type, headers={"Cache-Control": "no-store"})

    async def open_model_client(app):
        nonlocal client
        timeout = ClientTimeout(total=90, connect=5, sock_read=30)
        try:
            async with ClientSession(timeout=timeout) as client:
                app[HTTP_DIALOGUE] = HTTPDialogue(client, llm_url, llm_model, early_clause=early_clause)
                app[HTTP_SPEECH] = HTTPSpeech(client, tts_url, tts_model, tts_voice, tts_format)
                if avatar_input == "phrase":
                    app[HTTP_AVATAR] = HTTPAvatar(client, avatar_url)
                else:
                    app[HTTP_AVATAR] = StreamingHTTPAvatar(client, avatar_url, pipeline=avatar_input == "pipeline")
                yield
        finally:
            recognizer.close()

    client = None
    app = web.Application()
    for method, path in (("GET", "/api/avatars"), ("POST", "/api/avatars"), ("PUT", "/api/avatars/next"),
                         ("GET", "/api/avatars/{id:[0-9a-f]{64}}/preview"),
                         ("POST", "/api/avatars/{id:[0-9a-f]{64}}/prepare"),
                         ("GET", "/api/avatar-jobs/{id:[0-9a-f]{32}}")):
        app.router.add_route(method, path, library)
    app.router.add_get("/", index)
    app.router.add_get("/avatar/idle.jpg", avatar_poster)
    app.router.add_get("/ws", connect)
    app.router.add_static("/assets", ASSETS)
    app.cleanup_ctx.append(open_model_client)
    return app


def validate_endpoint(parser, flag, value, *, base=False):
    try:
        url = urlsplit(value)
        valid_location = not (url.query or url.fragment) if base else url.path not in ("", "/")
        if url.scheme in ("http", "https") and url.hostname and url.port != 0 and valid_location:
            return
    except ValueError:
        pass
    parser.error(f"{flag} 需要完整的 HTTP 或 HTTPS 接口地址")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm-url", default=DEFAULT_LLM_URL)
    parser.add_argument("--llm-model", default="default_model")
    parser.add_argument("--tts-url", required=True, help="完整的 HTTP 语音合成接口地址")
    parser.add_argument("--tts-model", required=True, help="语音合成服务使用的模型名或路径")
    parser.add_argument("--tts-voice", required=True, help="语音合成服务使用的音色")
    parser.add_argument("--buffer-ms", type=int, choices=(80, 160, 320), default=320,
                        help="浏览器未指定缓冲参数时使用的音画预缓冲时长")
    parser.add_argument("--avatar-input", choices=("phrase", "stream", "pipeline"), default="phrase",
                        help="整句人物接口、流式接口，或提前发送下一个 PCM 包的流式接口")
    parser.add_argument("--tts-format", choices=("wav", "pcm"), default="wav",
                        help="整句 WAV，或带 X-PCM-Rate 响应头的流式单声道 PCM16")
    parser.add_argument("--avatar-url", required=True, help="人物驱动 HTTP 服务的基础地址")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--asr", choices=RECOGNIZERS, default="sensevoice")
    parser.add_argument("--vad", choices=WINDOW_SIZES, default="silero")
    parser.add_argument("--asr-model-dir", type=Path, required=True,
                        help="包含 model.int8.onnx 和 tokens.txt 的识别模型目录")
    parser.add_argument("--vad-model", type=Path, required=True,
                        help="所选 VAD 的 ONNX 权重路径")
    parser.add_argument("--early-clause", action="store_true", help="允许在第一个完整分句处开始朗读")
    parser.add_argument("--vad-onset-ms", type=int, choices=(100, 150, 200), default=200,
                        help="确认开口所需的最短语音时长")
    args = parser.parse_args()
    validate_endpoint(parser, "--llm-url", args.llm_url)
    validate_endpoint(parser, "--tts-url", args.tts_url)
    validate_endpoint(parser, "--avatar-url", args.avatar_url, base=True)
    for name in ("llm_model", "tts_model", "tts_voice"):
        if not getattr(args, name).strip():
            parser.error(f"--{name.replace('_', '-')} 不能为空")
    try:
        validate_vad_model(args.vad_model, args.vad)
        recognizer = RECOGNIZERS[args.asr](args.asr_model_dir)
    except ModuleNotFoundError as exc:
        parser.error(f"{exc}。请安装 requirements.txt 中的依赖。")
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    app = create_app(recognizer, partial(SherpaVAD, args.vad_model, args.vad, onset_ms=args.vad_onset_ms),
                     llm_url=args.llm_url, llm_model=args.llm_model, tts_url=args.tts_url,
                     tts_model=args.tts_model, tts_voice=args.tts_voice, avatar_url=args.avatar_url,
                     avatar_input=args.avatar_input, tts_format=args.tts_format, early_clause=args.early_clause,
                     buffer_ms=args.buffer_ms)
    web.run_app(app, host="127.0.0.1", port=args.port)
