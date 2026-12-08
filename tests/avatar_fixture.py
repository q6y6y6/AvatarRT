"""Synthetic JPEG markers for service tests that do not decode images."""
import base64
import json

from aiohttp import web

from avatarrt.adapters.contracts import MEDIA_FRAME_BYTES

JPEG = b"\xff\xd8\xff\xd9"
FRAME_BYTES = MEDIA_FRAME_BYTES


class FixtureAvatar:
    async def render(self, pcm, start_frame):
        for _ in range(0, len(pcm), FRAME_BYTES):
            yield JPEG


async def render_avatar(request):
    pcm = await request.read()
    frames = (len(pcm) + FRAME_BYTES - 1) // FRAME_BYTES
    events = [{"type": "frame", "index": index, "jpeg": base64.b64encode(JPEG).decode()}
              for index in range(frames)]
    events.append({"type": "done", "frames": frames})
    return web.Response(text="\n".join(map(json.dumps, events)) + "\n",
                        content_type="application/x-ndjson")
