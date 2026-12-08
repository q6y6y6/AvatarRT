import argparse
import json
from pathlib import Path

from aiohttp import WSMsgType, web

from .adapters import Echo, EnergyMouth, LocalSpeech, Scripted
from .session import Session
from .voice import LocalVoiceModels, VoiceInput

ASSETS = Path(__file__).with_name("web")
DIALOGUES = {"scripted": Scripted, "echo": Echo}


def create_app(mode, voice_models=None):
    async def index(request):
        return web.FileResponse(ASSETS / "index.html")

    async def connect(request):
        origin = request.headers.get("Origin")
        if origin and origin != f"{request.scheme}://{request.host}":
            raise web.HTTPForbidden()
        ws = web.WebSocketResponse(max_msg_size=8192, heartbeat=30)
        await ws.prepare(request)
        session = Session(DIALOGUES[mode](), LocalSpeech(), EnergyMouth(), ws.send_json)

        def interrupt_answer():
            turn = session.active
            if turn is not None:
                session.interrupt(turn)
            return turn

        voice = (VoiceInput(voice_models, ws.send_json, interrupt_answer)
                 if voice_models is not None else None)
        try:
            if voice is not None:
                await ws.send_json({"type": "voice_available"})
            async for msg in ws:
                try:
                    if msg.type == WSMsgType.BINARY and voice is not None:
                        await voice.receive(msg.data)
                        continue
                    if msg.type != WSMsgType.TEXT:
                        break
                    data = json.loads(msg.data)
                    if not isinstance(data, dict):
                        raise ValueError("无效请求")
                    command = data.get("type")
                    if voice is not None and command in ("voice_start", "voice_stop"):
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
                            if voice is not None:
                                voice.supersede_with_text(turn)
                        else:
                            if voice is None or not isinstance(voice_ref, dict):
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
            if voice is not None:
                voice.stop()
            await session.close()
        return ws

    app = web.Application()
    app.router.add_get("/", index)
    app.router.add_get("/ws", connect)
    app.router.add_static("/assets", ASSETS)
    if voice_models is not None:
        async def close_voice_models(_app):
            voice_models.close()

        app.on_cleanup.append(close_voice_models)
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dialogue", choices=DIALOGUES, default="scripted")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--asr-model-dir", type=Path)
    parser.add_argument("--vad-model", type=Path)
    args = parser.parse_args()
    if bool(args.asr_model_dir) != bool(args.vad_model):
        parser.error("--asr-model-dir 和 --vad-model 必须同时指定")
    voice_models = None
    if args.asr_model_dir:
        try:
            voice_models = LocalVoiceModels(args.asr_model_dir, args.vad_model)
        except ModuleNotFoundError as exc:
            parser.error(f"{exc}。请安装 requirements-voice.txt 中的依赖。")
        except (FileNotFoundError, ValueError) as exc:
            parser.error(str(exc))
    web.run_app(create_app(args.dialogue, voice_models), host="127.0.0.1", port=args.port)
