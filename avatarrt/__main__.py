import argparse
import json
from pathlib import Path

from aiohttp import WSMsgType, web

from .adapters import Echo, EnergyMouth, LocalSpeech, Scripted
from .session import Session

ASSETS = Path(__file__).with_name("web")
DIALOGUES = {"scripted": Scripted, "echo": Echo}


def create_app(mode):
    async def index(request):
        return web.FileResponse(ASSETS / "index.html")

    async def connect(request):
        origin = request.headers.get("Origin")
        if origin and origin != f"{request.scheme}://{request.host}":
            raise web.HTTPForbidden()
        ws = web.WebSocketResponse(max_msg_size=8192, heartbeat=30)
        await ws.prepare(request)
        session = Session(DIALOGUES[mode](), LocalSpeech(), EnergyMouth(), ws.send_json)
        try:
            async for msg in ws:
                if msg.type != WSMsgType.TEXT:
                    break
                try:
                    data = json.loads(msg.data)
                    if not isinstance(data, dict) or type(data.get("turn")) is not int:
                        raise ValueError("无效轮次")
                    turn = data["turn"]
                    if data.get("type") == "ask":
                        question = data.get("text")
                        if not isinstance(question, str) or len(question) > 300:
                            raise ValueError("问题限 300 字")
                        session.start(turn, question)
                    elif data.get("type") == "stop":
                        session.interrupt(turn)
                    elif data.get("type") == "played":
                        session.played(turn)
                    else:
                        raise ValueError("未知指令")
                except ValueError:
                    await ws.close(code=1008, message=b"Invalid request")
                    break
        finally:
            await session.close()
        return ws

    app = web.Application()
    app.router.add_get("/", index)
    app.router.add_get("/ws", connect)
    app.router.add_static("/assets", ASSETS)
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dialogue", choices=DIALOGUES, default="scripted")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    web.run_app(create_app(args.dialogue), host="127.0.0.1", port=args.port)
