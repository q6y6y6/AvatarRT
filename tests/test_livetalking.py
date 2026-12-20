"""Exercise the LiveTalking boundary without importing its optional CUDA runtime."""
import asyncio
from contextlib import aclosing, chdir
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from aiohttp import WSServerHandshakeError
from aiohttp.test_utils import TestClient, TestServer
import numpy as np

from avatarrt.adapters.avatar.expression import TAGS, expression, schedule
from avatarrt.adapters.avatar.http_avatar import HTTPAvatar, StreamingHTTPAvatar
from avatarrt.adapters.avatar.livetalking.looks import apply_expression
from avatarrt.adapters.avatar.livetalking.worker import FeaturePool, LiveTalking, Phrase, configure, idle_loop
from avatarrt.adapters.avatar.phrase_service import create_app
from avatarrt.adapters.contracts import MEDIA_FRAME_BYTES
from avatar_fixture import JPEG


class ExpressionTests(unittest.TestCase):
    def test_reject_invalid_controls_before_inference(self):
        for invalid in (None, {}, {"emotion": []}, {"emotion": "other"}, {"emotion": "sad", "text": "x"},
                        {"emotion": "happy", "mix": {"sad": 1}}, {"mix": []}, {"mix": {}},
                        {"mix": {"neutral": 0}}, {"mix": {"fear": .6, "happy": .5}},
                        {"mix": {"other": .2}}, {"mix": {"happy": -1}}):
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                expression(invalid)
        for value in (True, "1", -1, 1.01, None, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                expression({"emotion": "happy", "strength": value})
            with self.assertRaises(ValueError):
                expression({"mix": {"angry": value}})
        for plan in (None, [], {}, [{"emotion": "happy"}] * 33):
            with self.assertRaises(ValueError):
                schedule(plan)

    def test_full_schedule_preserves_explicit_rest_and_implicit_neutral(self):
        request = [{"emotion": tag, "strength": 0} for tag in TAGS] * 4
        self.assertEqual(schedule(request), tuple(request))
        weights = {"happy": .5, "surprise": .3}
        result = expression({"mix": weights})
        weights["happy"] = 0
        self.assertEqual(result, {"mix": {"happy": .5, "surprise": .3}})

    def test_configure_leaves_ramp_length_to_livetalking(self):
        for ramp in (None, "12"):
            with (
                self.subTest(ramp=ramp), TemporaryDirectory() as tmp, chdir(tmp),
                patch.dict(os.environ), patch("sys.path", []),
            ):
                os.environ.pop("LT_LOOK_RAMP", None)
                if ramp:
                    os.environ["LT_LOOK_RAMP"] = ramp
                cfg = Path("ditto-weights/ditto_cfg")
                cfg.mkdir(parents=True)
                (cfg / "v0.4_hubert_cfg_pytorch.pkl").touch()
                configure(Path.cwd(), "demo")
                self.assertEqual(os.getenv("LT_LOOK_RAMP"), ramp)

    def test_stage_only_the_artifact_rows_actually_used(self):
        upload = Mock(side_effect=lambda feature: object())
        pool = FeaturePool(np.arange(129), upload)
        self.assertIs(pool[87], pool[87])
        self.assertIsNot(pool[0], pool[87])
        self.assertEqual([call.args[0] for call in upload.call_args_list], [87, 0])
        fresh = FeaturePool(np.arange(129), upload)
        self.assertIsNot(fresh[87], pool[87])

    def test_carry_only_the_previous_look_across_phrases(self):
        happy = expression({"emotion": "happy", "strength": .25})
        sad = expression({"emotion": "sad"})
        session = Mock()
        session.set_tag.return_value = {"look": {"frames": 17}}
        session._peek_looks.return_value = 123, []
        apply_expression(session, sad, happy)
        session._commit_looks.assert_called_once_with(123, 17)
        first, second = session.set_tag.call_args_list
        self.assertEqual(first.args, ("happy",))
        self.assertEqual(first.kwargs, {"intensity": .25})
        self.assertEqual(second.args, ("sad",))
        self.assertEqual(second.kwargs, {"intensity": None})  # Native recommended strength.

    def test_native_mix_receives_neutral_share_and_strength(self):
        weights = {"happy": .5, "sad": .3, "neutral": .2}
        session = Mock()
        session.set_mix.return_value = {"expression": "mix_test"}
        control = expression({"mix": weights, "strength": .75})
        self.assertEqual(apply_expression(session, control, {"emotion": "happy"}), "mix_test")
        session.set_mix.assert_called_once_with(weights, intensity=.75)
        session.set_tag.assert_not_called()

    def test_baked_mix_starts_at_rest_and_has_no_temporary_vector(self):
        session = Mock()
        session.set_mix.return_value = {"baked": "mix:happy=0.5,surprise=0.5", "look": {"frames": 17}}
        weights = {"happy": .5, "surprise": .5}
        self.assertIsNone(apply_expression(session, {"mix": weights}, {"emotion": "sad"}))
        session.set_mix.assert_called_once_with(weights, intensity=None)
        session.set_tag.assert_not_called()
        session._commit_looks.assert_not_called()

    def test_failed_tag_releases_native_pipeline(self):
        engine = LiveTalking("demo")
        engine.artifact = ({"avatar_id": "demo"},)
        engine.model, engine.session_class = {}, Mock()
        engine.session_class.return_value.set_tag.side_effect = ValueError("unsupported")
        with self.assertRaises(ValueError):
            engine.open(0)
        engine.session_class.return_value.infer_pipeline.stop.assert_called_once()


class NativeSession:
    def __init__(self):
        self.windows = []
        self.submitted = []
        self.resolved = []
        self.asr = SimpleNamespace(feat_fn=self.extract)
        self.stopped = Event()
        self.infer_pipeline = Mock()
        self.infer_pipeline.stop.side_effect = self.stopped.set

    def extract(self, window):
        self.windows.append(window.copy())
        return np.zeros((5, 1024))

    def _submit_batch(self, index, batch, *, speaking):
        assert speaking and batch[0].shape == (10, 1024) and len(batch[2]) == 10
        self.submitted.append(index)
        return index, list(range(5))

    def _resolve_batch(self, token):
        self.resolved.append(token)
        return range(5)

    def paste_back_frame(self, frame, look):
        assert frame == look
        return JPEG[:2] + bytes([look]) + JPEG[-2:]


class WorkerTests(unittest.IsolatedAsyncioTestCase):
    @patch("avatarrt.adapters.avatar.livetalking.worker.encode_jpeg", lambda frame: frame)
    def test_idle_only_visits_the_shared_rest_row(self):
        session = Mock()
        session._render_idle_batch.side_effect = lambda first, count, rows: [(rows[i], first + i) for i in range(count)]
        session.paste_back_frame.side_effect = lambda frame, look: (frame, look)
        self.assertEqual(idle_loop(session, 13), [(i, 13) for i in range(40)])

    def test_cancel_with_unresolved_gpu_work_drains_before_return(self):
        session = NativeSession()
        phrase = Phrase(session)
        self.assertEqual(list(phrase.push(bytes(19 * MEDIA_FRAME_BYTES), False)), [])
        self.assertEqual(session.submitted, [0])
        self.assertEqual(session.resolved, [])
        phrase.close()
        self.assertEqual(session.resolved, [0])

    async def client(self, *, enabled=True):
        self.opened = []

        def open_phrase(start, control=None):
            session = NativeSession()
            self.opened.append((start, control, session))
            return Phrase(session)

        engine = SimpleNamespace(name="fixture", open=open_phrase)
        client = TestClient(TestServer(create_app(engine, expressions=enabled)))
        await client.start_server()
        self.addAsyncCleanup(client.close)
        return client

    async def test_reject_before_upgrade_or_gpu_work(self):
        client = await self.client()
        for invalid in ("{", "null", '{"emotion":"sad","strength":1.1}', " " * 513):
            params = {"expression": invalid}
            self.assertEqual((await client.post("/render", params=params, data=b"00")).status, 400)
            with self.assertRaises(WSServerHandshakeError):
                await client.ws_connect("/render-stream", params=params)
        orphan = await client.post("/render", params={"previous_expression": '{"emotion":"happy"}'}, data=b"00")
        self.assertEqual(orphan.status, 400)
        self.assertFalse(self.opened)
        legacy = await self.client(enabled=False)
        params = {"expression": '{"emotion":"sad"}'}
        self.assertEqual((await legacy.post("/render", params=params, data=b"00")).status, 400)
        self.assertFalse(self.opened)

    @patch("avatarrt.adapters.avatar.livetalking.worker.encode_jpeg", lambda frame: frame)
    async def test_http_and_duplex_have_identical_samples_frames_and_context(self):
        client = await self.client()
        url = str(client.make_url("/"))
        control = expression({"mix": {"happy": .6, "sad": .4}, "strength": .75})
        audio = np.arange(23 * MEDIA_FRAME_BYTES // 2 + 1, dtype="<i2").tobytes()
        plain = HTTPAvatar(client.session, url)
        frames = [jpeg async for jpeg in plain.with_expression(control).render(audio, 8)]
        self.assertEqual(len(frames), 24)
        self.assertEqual([jpeg[2] for jpeg in frames], [0, 0, 1, 1, 2, 2, 3, 3, 4, 4] * 2 + [0, 0, 1, 1])
        self.assertFalse(plain.params)

        async def blocks():
            for offset in range(0, len(audio), 4102):
                yield audio[offset:offset + 4102]

        for pipeline in (False, True):
            stream = StreamingHTTPAvatar(client.session, url, pipeline=pipeline).with_expression(control)
            pairs = [pair async for pair in stream.render_stream(blocks(), lambda: 8)]
            self.assertEqual(b"".join(pcm for pcm, _ in pairs), audio)
            self.assertEqual([jpeg for _, jpeg in pairs], frames)
        self.assertEqual(len(self.opened), 3)
        for start, actual, session in self.opened:
            self.assertEqual((start, actual), (8, control))
            self.assertEqual(session.submitted, [0, 10, 20])
            self.assertEqual(session.resolved, session.submitted)
            self.assertEqual(len(session.windows), 6)
            self.assertEqual(session.windows[0].shape, (6480,))
            np.testing.assert_allclose(session.windows, self.opened[0][2].windows, atol=1e-6)
            self.assertTrue(session.stopped.wait(1))
            session.infer_pipeline.stop.assert_called_once()

    @patch("avatarrt.adapters.avatar.livetalking.worker.encode_jpeg", lambda frame: frame)
    async def test_cancelled_stream_leaves_next_phrase_at_rest(self):
        client = await self.client()
        stream = StreamingHTTPAvatar(client.session, str(client.make_url("/")))

        async def blocks():
            yield bytes(20 * MEDIA_FRAME_BYTES)

        active = stream.with_expression({"emotion": "sad"})
        async with aclosing(active.render_stream(blocks(), lambda: 0)) as frames:
            await anext(frames)
        async with asyncio.timeout(3):
            result = [frame async for frame in stream.render(b"00", 0)]
        self.assertEqual(len(result), 1)
        self.assertIsNone(self.opened[1][1])
        interrupted = self.opened[0][2]
        self.assertEqual(interrupted.resolved, interrupted.submitted)
        self.assertTrue(interrupted.stopped.wait(1))
        interrupted.infer_pipeline.stop.assert_called_once()
