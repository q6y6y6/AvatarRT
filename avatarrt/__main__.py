import argparse
import json
from pathlib import Path
from urllib.parse import urlsplit

from aiohttp import ClientSession, ClientTimeout, WSMsgType, web

from .adapters import Echo, EnergyMouth, LocalSpeech, Scripted
from .adapters.asr.sensevoice import LocalVoiceModels
from .adapters.dialogue.http_dialogue import HTTPDialogue
from .adapters.tts.http_speech import HTTPSpeech
from .session import Session
from .voice_input import VoiceInput

ASSETS = Path(__file__).with_name("web")
DIALOGUES = {"scripted": Scripted, "echo": Echo}
HTTP_DIALOGUE = web.AppKey("http_dialogue", HTTPDialogue)
HTTP_SPEECH = web.AppKey("http_speech", HTTPSpeech)
DEFAULT_LLM_URL = "http://127.0.0.1:19190/v1/chat/completions"


def create_app(mode, voice_models, *, llm_url=DEFAULT_LLM_URL, llm_model="default_model",
               tts="system", tts_url="", tts_model="", tts_voice=""):
    async def index(request):
        return web.FileResponse(ASSETS / "index.html")

    async def connect(request):
        origin = request.headers.get("Origin")
        if origin and origin != f"{request.scheme}://{request.host}":
            raise web.HTTPForbidden()
        ws = web.WebSocketResponse(max_msg_size=8192, heartbeat=30)
        await ws.prepare(request)
        dialogue = request.app[HTTP_DIALOGUE] if mode == "http" else DIALOGUES[mode]()
        speech = request.app[HTTP_SPEECH] if tts == "http" else LocalSpeech()
        session = Session(dialogue, speech, EnergyMouth(), ws.send_json)

        def interrupt_answer():
            turn = session.active
            if turn is not None:
                session.interrupt(turn)
            return turn

        voice = VoiceInput(voice_models, ws.send_json, interrupt_answer)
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
                        voice_ref = data.get("voice")
                        if voice_ref is None:
                            question = data.get("text")
                            if not isinstance(question, str) or len(question) > 300:
                                raise ValueError("问题限 300 字")
                            session.start(turn, question)
                            voice.supersede_with_text(turn)
                        else:
                            if not isinstance(voice_ref, dict):
                                raise ValueError("无效语音请求")
                            question = voice.take_transcript(voice_ref.get("capture"),
                                                             voice_ref.get("revision"))
                            if question is None:
                                await ws.send_json(dict(type="error", turn=turn, text="这段语音已过期"))
                                continue
                            session.start(turn, question)
                    elif command == "stop":
                        session.interrupt(turn)
                    elif command == "played":
                        session.played(turn)
                    else:
                        raise ValueError("未知指令")
                except ValueError:
                    await ws.close(code=1008, message=b"Invalid request")
                    break
        finally:
            voice.stop()
            await session.close()
        return ws

    async def close_voice_models(_app):
        voice_models.close()

    app = web.Application()
    app.router.add_get("/", index)
    app.router.add_get("/ws", connect)
    app.router.add_static("/assets", ASSETS)
    app.on_cleanup.append(close_voice_models)
    if mode == "http" or tts == "http":
        async def open_model_client(app):
            timeout = ClientTimeout(total=90, connect=5, sock_read=30)
            async with ClientSession(timeout=timeout) as client:
                if mode == "http":
                    app[HTTP_DIALOGUE] = HTTPDialogue(client, llm_url, llm_model)
                if tts == "http":
                    app[HTTP_SPEECH] = HTTPSpeech(client, tts_url, tts_model, tts_voice)
                yield

        app.cleanup_ctx.append(open_model_client)
    return app


def validate_endpoint(parser, flag, value):
    try:
        url = urlsplit(value)
        if (url.scheme in ("http", "https") and url.hostname and url.port != 0
                and url.path not in ("", "/")):
            return
    except ValueError:
        pass
    parser.error(f"{flag} 需要完整的 HTTP 或 HTTPS 接口地址")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dialogue", choices=(*DIALOGUES, "http"), default="scripted")
    parser.add_argument("--llm-url", default=DEFAULT_LLM_URL)
    parser.add_argument("--llm-model", default="default_model")
    parser.add_argument("--tts", choices=("system", "http"), default="system")
    parser.add_argument("--tts-url", default="", help="完整的 HTTP 语音合成接口地址")
    parser.add_argument("--tts-model", default="", help="语音合成服务使用的模型名或路径")
    parser.add_argument("--tts-voice", default="", help="语音合成服务使用的音色")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--asr-model-dir", type=Path, required=True,
                        help="包含 model.int8.onnx 和 tokens.txt 的 SenseVoice 目录")
    parser.add_argument("--vad-model", type=Path, required=True,
                        help="silero_vad.onnx 的文件路径")
    args = parser.parse_args()
    if args.dialogue == "http":
        validate_endpoint(parser, "--llm-url", args.llm_url)
        if not args.llm_model.strip():
            parser.error("--llm-model 不能为空")
    if args.tts == "http":
        validate_endpoint(parser, "--tts-url", args.tts_url)
        if not args.tts_model.strip() or not args.tts_voice.strip():
            parser.error("--tts http 需要指定 --tts-model 和 --tts-voice")
    try:
        voice_models = LocalVoiceModels(args.asr_model_dir, args.vad_model)
    except ModuleNotFoundError as exc:
        parser.error(f"{exc}。请安装 requirements.txt 中的依赖。")
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    app = create_app(args.dialogue, voice_models, llm_url=args.llm_url, llm_model=args.llm_model,
                     tts=args.tts, tts_url=args.tts_url, tts_model=args.tts_model, tts_voice=args.tts_voice)
    web.run_app(app, host="127.0.0.1", port=args.port)
