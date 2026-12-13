"""Pair phrase PCM with renderer frames, including legacy complete-phrase renderers."""
from ..contracts import MEDIA_FRAME_BYTES, InvalidMedia, closing_stream


async def render_phrase(avatar, samples, phase):
    stream = getattr(avatar, "render_stream", None)
    if stream is not None:
        async with closing_stream(stream(samples, phase)) as frames:
            async for pair in frames:
                yield pair
        return

    audio = bytearray()
    async for block in samples:
        audio.extend(block)
    sent = 0
    async with closing_stream(avatar.render(bytes(audio), phase())) as frames:
        async for jpeg in frames:
            pcm = audio[sent:sent + MEDIA_FRAME_BYTES]
            if not pcm:
                raise InvalidMedia("人物驱动返回了多余画面")
            sent += len(pcm)
            yield pcm, jpeg
    if sent != len(audio):
        raise InvalidMedia("人物驱动画面提前结束")
