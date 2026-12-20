"""Serve a separately installed LiveTalking Ditto snapshot with AvatarRT's phrase protocol."""
import argparse
from contextlib import chdir
import os
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace

from aiohttp import web
import numpy as np
import soxr

from ...contracts import AVATAR_FPS, INPUT_RATE, MEDIA_FRAME_BYTES, RATE
from ..expression import TAGS
from ..frames import encode_jpeg
from ..phrase_service import create_app
from .looks import apply_expression

# Native HuBERT uses three rows of history, five output rows and two
# look-ahead rows, plus 80 samples for the convolution at the right edge.
ROWS = 10
REPEAT = 2
HOP = INPUT_RATE // AVATAR_FPS
LEFT = 3 * HOP
STRIDE = 5 * HOP
WINDOW = 2 * STRIDE + 80
REQUIRED = WINDOW + STRIDE
REST = {"emotion": "neutral", "strength": 0}


def configure(root, avatar_id):
    """Run in a private working directory. The upstream loader rewrites its config pickle."""
    if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_-]{0,95}", avatar_id):
        raise ValueError("无效的 LiveTalking 人物名称")
    source = root / "livetalking"
    weights = root / "ditto-weights"
    cfg = Path.cwd() / "ditto.pkl"
    shutil.copyfile(weights / "ditto_cfg/v0.4_hubert_cfg_pytorch.pkl", cfg)
    directory = Path("data/avatars")
    directory.mkdir(parents=True)
    (directory / avatar_id).symlink_to(source / directory / avatar_id, target_is_directory=True)
    sys.path.insert(0, str(source))
    donor = source / "data/idle_motion.npz"
    os.environ.update(
        LT_IDLE_DONOR=str(donor) if donor.is_file() else "",
        DITTO_HOME=str(root / "ditto-probe"), DITTO_CFG=str(cfg), DITTO_WEIGHTS=str(weights / "ditto_pytorch"),
        DITTO_DECODE_B10_ENGINE=str(weights / "warp_b5_engines/decoder_b5_fp16.engine"),
        DITTO_RENDER_SIZE="512", LT_ROW_MS="40", LT_FRAME_ROWS=str(REPEAT),
        DITTO_POSE_STREAM="1", LT_LOOK_RAMP="4", LT_LAG_CATCHUP="off", LT_AVSYNC="drop", LT_POSE_ONLY="0",
    )


class FeaturePool(dict):
    """The native warp engine indexes this pool by original artifact row."""

    def __init__(self, rows, upload):
        super().__init__()
        self.rows, self.upload = rows, upload

    def __missing__(self, index):
        self[index] = self.upload(self.rows[index])
        return self[index]


def session_factory():
    import onnxruntime as ort
    import torch
    from avatars.audio_features.pcm import make_ditto_feat_fn
    from avatars.ditto_avatar import DITTO_WEIGHTS, DittoReal

    path = os.path.join(DITTO_WEIGHTS, "aux_models", "hubert_streaming_fix_kv.onnx")
    # Leave space for the LLM and TTS on a 12 GiB card. Keep the native window
    # selection and pooling, but supply one stateless HuBERT with a smaller arena.
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    cuda = {"arena_extend_strategy": "kSameAsRequested", "cudnn_conv_use_max_workspace": "0"}
    model = ort.InferenceSession(path, options, providers=[("CUDAExecutionProvider", cuda)])
    if model.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("HuBERT requires onnxruntime-gpu with CUDA")

    def encode(window):
        return model.run(None, {"input_values": window.reshape(1, -1)})[0]

    features = make_ditto_feat_fn(path, "cuda", {(path, "cuda"): encode})

    class PhraseSession(DittoReal):
        def _make_feat_fn(self):
            return features

        def _prime_f_s(self):
            # Each phrase exclusively owns the warp engine. Upload the few rows
            # visited by its walk, not the entire 129-row bank (~1 GiB).
            device = self.warp.device

            def upload(row):
                return torch.as_tensor(np.ascontiguousarray(row[None]), dtype=torch.float32, device=device)

            self.warp._f_s_pool = FeaturePool(self.f_s_list, upload)

    return PhraseSession


class LiveTalking:
    name = "livetalking"

    def __init__(self, avatar_id):
        self.avatar_id = avatar_id

    def warmup(self):
        from avatars.ditto import look, tags
        from avatars.ditto_avatar import DittoReal, device, load_avatar, load_model

        if device.type != "cuda":
            raise RuntimeError("LiveTalking Ditto requires CUDA")
        if not (hasattr(DittoReal, "set_mix") and hasattr(look, "target") and hasattr(tags, "look_ramp")):
            raise RuntimeError("请更新 LiveTalking 至支持强度校准和 set_mix 的版本")
        self.artifact = load_avatar(self.avatar_id)
        marker, images = self.artifact[:2]
        table = look.parse(marker, len(images))
        if not table or not set(TAGS) <= table["tags"].keys() or not 0 <= table["rest"] < len(images):
            raise ValueError("需要包含八种表情的 Ditto 人物素材")
        self.model = load_model()
        if getattr(self.model["dec"], "batch", None) != ROWS // REPEAT:
            raise ValueError("需要五帧 TensorRT 解码器")
        self.session_class = session_factory()
        self.details = dict(emotions=TAGS, ramp=table["ramp"], decoder_batch=ROWS // REPEAT,
                            picture_fps=AVATAR_FPS / REPEAT, mix="set_mix")
        phrase = self.open(0)
        try:
            # Never play the raw artifact as a movie: that would cycle through every emotion.
            self.idle = idle_loop(phrase.session, table["rest"])
            list(phrase.push(bytes(2), True))
        finally:
            phrase.close()

    def open(self, start, expression=None, previous=None):
        # start is a playback phase in the idle loop, never a look index.
        control = expression or REST
        opt = SimpleNamespace(avatar_id=self.avatar_id, sessionid=0, fps=AVATAR_FPS, batch_size=ROWS,
                              l=0, r=0, tts=None, transport=None)
        session = self.session_class(opt, self.model, self.artifact)
        try:
            phrase = Phrase(session)
            phrase.mix_name = apply_expression(session, control, previous)
            return phrase
        except BaseException:
            session.infer_pipeline.stop()
            raise


def idle_loop(session, rest):
    frames = []
    count = ROWS // REPEAT
    for first in range(0, 40, count):
        crops = session._render_idle_batch(first, count, [rest] * count)
        if len(crops) != count:
            raise RuntimeError("LiveTalking 待机渲染未返回完整批次")
        for look, crop in crops:
            frames.append(encode_jpeg(session.paste_back_frame(crop, look)))
    return frames


class Phrase:
    def __init__(self, session):
        self.session = session
        self.mix_name = None
        self.resampler = soxr.ResampleStream(RATE, INPUT_RATE, 1, dtype="float32")
        self.audio = np.zeros(LEFT, dtype=np.float32)
        self.size = self.submitted = 0
        self.pending = None

    def push(self, pcm, final):
        self.size += len(pcm)
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        self.audio = np.concatenate((self.audio, self.resampler.resample_chunk(samples, last=final)))
        total = (self.size + MEDIA_FRAME_BYTES - 1) // MEDIA_FRAME_BYTES
        while self.submitted < total and (len(self.audio) >= REQUIRED or final):
            window = self.audio[:REQUIRED]
            if len(window) < REQUIRED:
                window = np.pad(window, (0, REQUIRED - len(window)))
            keep = min(ROWS, total - self.submitted)
            # Keep one native batch in flight while the next pose is prepared.
            # Its token owns its look indices, including across a ramp change.
            previous = self.pending
            self.pending = self.submit(window, keep)
            self.submitted += keep
            self.audio = self.audio[ROWS * HOP:]
            if previous is not None:
                yield from self.resolve(*previous)
        if final and self.pending is not None:
            last, self.pending = self.pending, None
            yield from self.resolve(*last)

    def submit(self, window, keep):
        session = self.session
        features = np.concatenate([session.asr.feat_fn(window[i:i + WINDOW]) for i in (0, STRIDE)])
        if features.shape != (ROWS, 1024):
            raise RuntimeError("LiveTalking HuBERT 特征维度不兼容")
        audio = window[LEFT:LEFT + ROWS * HOP].reshape(ROWS, HOP)
        levels = np.sqrt(np.mean(audio ** 2, axis=1))
        token, looks = session._submit_batch(self.submitted, (features, None, levels), speaking=True)
        return token, looks, keep

    def resolve(self, token, looks, keep):
        session = self.session
        frames = session._resolve_batch(token)
        if len(frames) != ROWS // REPEAT or len(looks) != len(frames):
            raise RuntimeError("LiveTalking 渲染未返回完整批次")
        for i, (frame, look) in enumerate(zip(frames, looks, strict=True)):
            if i * REPEAT >= keep:
                break
            jpeg = encode_jpeg(session.paste_back_frame(frame, look))
            for _ in range(min(REPEAT, keep - i * REPEAT)):
                yield jpeg

    def close(self):
        try:
            # A disconnected client may leave a submitted batch. Drain it before
            # handing the shared warp and decoder to the next session.
            if self.pending is not None:
                self.session._resolve_batch(self.pending[0])
        finally:
            # stop() joins an idle queue reader with a half-second poll timeout.
            Thread(target=self.session.infer_pipeline.stop, daemon=True).start()
            if self.mix_name:
                from avatars.ditto.expression import MEASURED
                MEASURED.pop(self.mix_name, None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--avatar-id", required=True)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    root = args.workspace.resolve()
    with TemporaryDirectory(prefix="avatarrt-lt-") as private, chdir(private):
        configure(root, args.avatar_id)
        engine = LiveTalking(args.avatar_id)
        app = create_app(engine, warmup=engine.warmup, expressions=True)
        web.run_app(app, host="127.0.0.1", port=args.port, handler_cancellation=True)


if __name__ == "__main__":
    main()
