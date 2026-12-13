import asyncio
from contextlib import aclosing
from importlib.util import find_spec
from threading import Event
from unittest import IsolatedAsyncioTestCase, TestCase, skipUnless
from unittest.mock import Mock

import numpy as np
import soxr
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from avatarrt.adapters.avatar.http_avatar import StreamingHTTPAvatar
from avatarrt.adapters.avatar.phrase import render_phrase
from avatarrt.adapters.avatar.wav2lip.features import PhraseFeatures
from avatarrt.adapters.contracts import MEDIA_FRAME_BYTES, RATE
from avatarrt.adapters.tts.http_speech import HTTPSpeech
from avatarrt.adapters.tts.qwen.worker import QwenSpeech, create_app as speech_app
from avatarrt.session import Session


async def fragments(pcm, sizes):
    start = 0
    for n in sizes:
        if start < len(pcm):
            yield pcm[start:start+n]
            start += n
    if start < len(pcm):
        yield pcm[start:]


class FeaturesTests(TestCase):
    def test_first_batches_do_not_wait_for_a_full_steady_batch(self):
        raw = np.zeros(882, dtype="<i2").tobytes()
        for startup in (1, 2, 4):
            with self.subTest(startup=startup):
                state = PhraseFeatures()
                batches = []
                renderer = Mock(melspectrogram=lambda x: np.zeros((80, len(x)//200+1)),
                                batch=lambda mel, start, first, count, mel_start: count)
                for _ in range(26):
                    state.push(raw, False)
                    batches.extend(state.batches(renderer, 0, 4, False, startup))
                    if not batches:
                        # A full analysis window for the last frame in this batch is sufficient.
                        last_column = (startup-1)*80//25
                        self.assertLess(len(state.audio), (last_column+15)*200+400)
                self.assertEqual(batches[:4//startup], [startup]*(4//startup))
                self.assertGreater(len(batches), 4//startup)
                self.assertEqual(set(batches[4//startup:]), {4})

    def test_adaptive_batch_waits_for_the_opening_and_three_complete_windows(self):
        state = PhraseFeatures(adaptive=True)
        state.size = MEDIA_FRAME_BYTES * 24
        # At frame 0 the first three mel windows are complete. Hold for the fourth.
        state.audio = np.zeros((6 + 15) * 200 + 400)
        self.assertIsNone(state.next_batch(4, False, 4))
        state.frame = 12
        end = (44 + 15) * 200 + 400  # Frame 14's final centred FFT.
        state.audio = np.zeros(end - 1)
        self.assertIsNone(state.next_batch(4, False, 4))
        state.audio = np.zeros(end)
        self.assertEqual(state.next_batch(4, False, 4), (3, end))
        state.audio = np.zeros(end + 800)
        self.assertEqual(state.next_batch(4, False, 4), (4, end + 800))

    def test_irregular_blocks_match_complete_phrase_windows(self):
        for adaptive in (False, True):
            with self.subTest(adaptive=adaptive):
                self.check_phrase_windows(adaptive)

    def check_phrase_windows(self, adaptive):
        rng = np.random.default_rng(313)
        # A centred STFT with the model's actual FFT/hop and pre-emphasis.
        def spectrum(x):
            y = np.pad(x - .97 * np.r_[np.float32(0), x[:-1]], 400)
            windows = np.lib.stride_tricks.sliding_window_view(y, 800)[::200]
            return np.abs(np.fft.rfft(windows, axis=1)).T
        for size in (1, 881, 882, 883, RATE * 2 + 37):
            raw = rng.integers(-16000, 16001, size, dtype=np.int16)
            ref = soxr.resample(raw.astype(np.float32)/32768, RATE, 16000)
            mel = spectrum(np.pad(ref, (0, 3200)))
            generated = []

            def batch(local, start, first, count, mel_start, *, mel=mel, generated=generated):
                self.assertEqual(start, 19)
                for i in range(first, first+count):
                    self.assertEqual(i, len(generated))
                    col = i * 80 // 25
                    np.testing.assert_allclose(local[:, col-mel_start:col-mel_start+16],
                                               mel[:, col:col+16], atol=2e-5)
                    generated.append(i)
                return []
            renderer = Mock(melspectrogram=spectrum, batch=batch)
            state = PhraseFeatures(adaptive=adaptive)
            for i in range(0, size, 467):
                state.push(raw[i:i+467].tobytes(), False)
                list(state.batches(renderer, 19, 4, False, first_batch=1))
            state.push(b"", True)
            list(state.batches(renderer, 19, 4, True, first_batch=1))
            self.assertEqual(len(generated), (size+881)//882)


class StreamingTests(IsolatedAsyncioTestCase):
    async def open(self, app):
        client = TestClient(TestServer(app, handler_cancellation=True))
        await client.start_server()
        self.addAsyncCleanup(client.close)
        return client

    async def test_legacy_renderer_without_aclose(self):
        class FrameIterator:
            def __aiter__(self):
                return self
            async def __anext__(self):
                if getattr(self, "done", False):
                    raise StopAsyncIteration
                self.done = True
                return b"jpeg"

        avatar = Mock(spec=["render"], render=Mock(return_value=FrameIterator()))
        pairs = [pair async for pair in render_phrase(avatar, fragments(b"ab", []), lambda: 0)]
        self.assertEqual(pairs, [(b"ab", b"jpeg")])

    async def test_late_pcm_cannot_start_or_finish_a_cancelled_render(self):
        waiting = asyncio.Event()
        release = asyncio.Event()

        class Speech:
            async def synthesize(self, text):
                waiting.set()
                try:
                    await release.wait()
                except asyncio.CancelledError:
                    yield b"ab"

        class Dialogue:
            async def reply(self, question, history):
                yield question

        avatar = Mock(spec=["render"])
        events = []
        async def send(message):
            events.append(message["type"])

        session = Session(Dialogue(), Speech(), avatar, send)
        session.start(1, "旧问题")
        task = session.task
        await asyncio.wait_for(waiting.wait(), 1)
        session.interrupt(1)
        await asyncio.wait_for(task, 1)
        avatar.render.assert_not_called()
        self.assertEqual(events, ["text"])
        await session.close()

    async def test_pcm_partial_network_samples_and_truncated_tail(self):
        raw = np.arange(2897, dtype="<i2")
        async def handler(request):
            response = web.StreamResponse(headers={"X-PCM-Rate": "24000", "Content-Type": "application/octet-stream"})
            await response.prepare(request)
            data = raw.tobytes()
            await response.write(data[:375])
            await asyncio.sleep(.01)
            await response.write(data[375:] + (b"x" if (await request.json())["input"] == "bad" else b""))
            return response
        app = web.Application()
        app.router.add_post("/speech", handler)
        c = await self.open(app)
        adapter = HTTPSpeech(c.session, str(c.make_url('/speech')), "model", "voice", "pcm")
        pcm = b"".join([block async for block in adapter.synthesize("ok")])
        ref = soxr.resample(raw, 24000, RATE)
        np.testing.assert_allclose(np.frombuffer(pcm, dtype="<i2"), ref, atol=2)
        with self.assertRaisesRegex(RuntimeError, "截断"):
            _ = [block async for block in adapter.synthesize("bad")]

    async def test_cancel_stream_releases_generator_and_next_request(self):
        started, release, closed = Event(), Event(), Event()
        def generate(**kwargs):
            try:
                yield np.ones(8192, dtype=np.float32), 24000, None
                if kwargs["text"] == "old":
                    started.set()
                    release.wait(3)
                yield np.ones(111, dtype=np.float32), 24000, None
            finally:
                closed.set()
        engine = QwenSpeech.__new__(QwenSpeech)
        engine.engine = Mock(generate_custom_voice_streaming=generate)
        client = await self.open(speech_app(engine, "m", "v"))
        speech = HTTPSpeech(client.session, str(client.make_url("/v1/audio/speech")), "m", "v", "pcm")
        async with aclosing(speech.synthesize("old")) as old:
            self.assertTrue(await anext(old))
            self.assertTrue(await asyncio.to_thread(started.wait, 1))
        release.set()
        self.assertTrue(await asyncio.to_thread(closed.wait, 2))
        self.assertTrue([block async for block in speech.synthesize("new")])

    @skipUnless(find_spec("torch") and find_spec("cv2"), "requires the renderer environment")
    async def test_worker_and_client_agree_on_maximum_block_and_partial_tail(self):
        from avatarrt.adapters.avatar.wav2lip.worker import create_app
        renderer = Mock(melspectrogram=lambda x: np.zeros((80, len(x)//200+1), np.float32),
                        batch=lambda mel,start,first,count,mel_start: [b"\xff\xd8X\xff\xd9"]*count)
        client = await self.open(create_app(renderer))
        driver = StreamingHTTPAvatar(client.session, str(client.make_url("/")))
        raw = b"ab" * (882*32+13)
        pairs = [pair async for pair in driver.render_stream(fragments(raw,[2,4*MEDIA_FRAME_BYTES]),lambda:0)]
        self.assertEqual(b"".join(p for p,_ in pairs),raw)
        self.assertEqual(len(pairs),33)
