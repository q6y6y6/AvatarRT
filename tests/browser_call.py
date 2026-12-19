"""Run with python -I after installing the wheel, OpenCV and Playwright Core."""
import asyncio
import base64
import json
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import cv2
import numpy as np
from aiohttp import web
from aiohttp.test_utils import TestServer

from avatarrt.__main__ import create_app
from avatarrt.adapters.contracts import MEDIA_FRAME_BYTES, MEDIA_FRAME_SAMPLES, RATE


class OneUtterance:
    """End the first non-silent microphone packet without waiting for a VAD model."""

    heard = False

    def accept(self, samples):
        if not self.heard and np.max(np.abs(samples)) > .001:
            self.heard = True
            return False, [samples]
        return False, []


def jpeg(color):
    return cv2.imencode(".jpg", np.full((32, 48, 3), color, np.uint8))[1].tobytes()


async def health(request):
    return web.json_response({"ready": True})


async def idle(request):
    return web.Response(body=jpeg((0, 0, 255)), content_type="image/jpeg")


async def dialogue(request):
    question = (await request.json())["messages"][-1]["content"]
    event = json.dumps({"choices": [{"delta": {"content": "收到" + question}}]})
    return web.Response(text=f"data: {event}\n\ndata: [DONE]\n\n", content_type="text/event-stream")


async def speech(request):
    assert (await request.json())["input"] == "收到测试"
    # 30 frames exceed the gateway's one-second window: playback progress must arrive.
    tone = np.sin(np.arange(30 * MEDIA_FRAME_SAMPLES) * (440 * 2 * np.pi / RATE))
    return web.Response(body=(tone * 4000).astype("<i2").tobytes(), headers={"X-PCM-Rate": str(RATE)})


async def render(request):
    assert json.loads(request.query["expression"]) == {"mix": {"happy": .5, "surprise": .3, "neutral": .2}, "strength": .5}
    count = len(await request.read()) // MEDIA_FRAME_BYTES
    green = base64.b64encode(jpeg((0, 255, 0))).decode()
    events = [dict(type="frame", index=i, jpeg=green) for i in range(count)]
    events.append(dict(type="done", frames=count))
    return web.Response(text="\n".join(map(json.dumps, events)) + "\n", content_type="application/x-ndjson")


async def main():
    models = web.Application()
    models.add_routes([web.get("/health", health), web.get("/idle.jpg", idle), web.post("/render", render),
                       web.post("/dialogue", dialogue), web.post("/speech", speech)])
    async with TestServer(models) as worker:
        url = str(worker.make_url("/")).rstrip("/")
        recognizer = Mock(transcribe=AsyncMock(return_value="测试"))
        app = create_app(recognizer, OneUtterance, avatar_url=url, llm_url=url + "/dialogue",
                         tts_url=url + "/speech", tts_format="pcm", tts_model="test", tts_voice="test", library=False,
                         avatar_emotions=True)
        async with TestServer(app) as gateway:
            node = await asyncio.create_subprocess_exec("node", Path(__file__).with_suffix(".cjs"),
                                                        str(gateway.make_url("/")))
            try:
                await asyncio.wait_for(node.wait(), timeout=45)
            finally:
                if node.returncode is None:
                    node.kill()
                    await node.wait()
            if node.returncode:
                raise SystemExit(node.returncode)
            recognizer.transcribe.assert_awaited_once()


if __name__ == "__main__":
    asyncio.run(main())
