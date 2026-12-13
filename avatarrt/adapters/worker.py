"""Lifecycle of one serialized inference worker in an aiohttp service."""
import asyncio
from concurrent.futures import ThreadPoolExecutor

# The gateway can wait 15 s for playback progress, then 45 s for the next TTS packet.
WRITE_TIMEOUT = 20
PCM_IDLE_TIMEOUT = 75


async def stream_io(request, operation, *, receiving=False):
    """Bound one transport operation, never inference or the duration of the phrase."""
    try:
        async with asyncio.timeout(PCM_IDLE_TIMEOUT if receiving else WRITE_TIMEOUT):
            return await operation
    except TimeoutError as exc:
        # A normal EOF would make a truncated headerless PCM response look complete.
        if request.transport is not None:
            request.transport.abort()
        raise asyncio.CancelledError from exc


def inference_thread(app, name, warmup=None):
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=name)

    async def lifespan(_app):
        try:
            # CUDA handles are thread-local. Do the first forward pass on the serving thread.
            if warmup is not None:
                await asyncio.get_running_loop().run_in_executor(pool, warmup)
            yield
        finally:
            await asyncio.to_thread(pool.shutdown, wait=True, cancel_futures=True)

    app.cleanup_ctx.append(lifespan)
    return pool
