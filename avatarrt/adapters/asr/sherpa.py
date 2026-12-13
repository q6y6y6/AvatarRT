"""Run offline sherpa-onnx recognizers on a dedicated CPU thread."""
import asyncio
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Lock

from ..contracts import INPUT_RATE, InputSamples


class SherpaRecognizer:
    def __init__(self, asr_directory, load_model):
        model_path = asr_directory / "model.int8.onnx"
        tokens_path = asr_directory / "tokens.txt"
        for path in (model_path, tokens_path):
            if not path.is_file():
                raise FileNotFoundError(f"语音模型文件不存在：{path}")

        self._recognizer = load_model(str(model_path), str(tokens_path))
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="avatarrt-asr")
        self._requests: deque[Future[None]] = deque()
        self._lock = Lock()
        self._closed = False

    def _decode(self, samples: InputSamples) -> str:
        stream = self._recognizer.create_stream()
        stream.accept_waveform(INPUT_RATE, samples)
        self._recognizer.decode_stream(stream)
        return stream.result.text.strip()

    def _release(self, ticket):
        with self._lock:
            active = self._requests[0] is ticket
            self._requests.remove(ticket)
            if not active:
                ticket.cancel()
            elif self._requests and not self._closed:
                self._requests[0].set_result(None)

    async def transcribe(self, samples: InputSamples) -> str:
        # Cancelled executor entries retain their PCM until the native decoder returns.
        # Queue only loop-independent admission tickets, keeping samples with the caller.
        ticket = Future()
        with self._lock:
            if self._closed:
                raise RuntimeError("语音识别已关闭")
            self._requests.append(ticket)
            first = len(self._requests) == 1
        try:
            if not first:
                await asyncio.shield(asyncio.wrap_future(ticket))
            with self._lock:
                if self._closed:  # Shutdown can race a newly granted request.
                    raise asyncio.CancelledError
                job = self._executor.submit(self._decode, samples)
        except BaseException:
            self._release(ticket)
            raise
        # Cancelling an awaiter cannot stop an in-progress native call.
        job.add_done_callback(lambda _: self._release(ticket))
        return await asyncio.wrap_future(job)

    def close(self):
        with self._lock:
            self._closed = True
            for ticket in self._requests:
                ticket.cancel()
        self._executor.shutdown(wait=False, cancel_futures=True)
