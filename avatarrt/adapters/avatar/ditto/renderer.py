"""LiveTalking Ditto TensorRT adapter."""
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import cv2
import numpy as np
import soxr

from ...contracts import MEDIA_FRAME_BYTES, RATE
from ..frames import encode_jpeg, source_index
from ..portrait import fingerprint, discard_cached_portrait


class Ditto:
    name = "ditto"

    def __init__(self, workspace, video, hubert_device):
        os.chdir(workspace)
        weights = workspace / "ditto-weights"
        cfg = weights / "ditto_cfg/v0.4_hubert_cfg_pytorch.pkl"
        if cfg.resolve(strict=True) != cfg or cfg.stat().st_nlink != 1:
            raise ValueError("Ditto rewrites its configuration. Supply a private copy.")
        os.environ.update(DITTO_HOME=str(workspace / "ditto-src"),
                          DITTO_CFG=str(cfg), DITTO_WEIGHTS=str(weights / "ditto_pytorch"))
        from avatars.ditto_avatar import DittoReal, load_model

        sys.path.insert(0, str(workspace / "ditto-src"))
        from core.atomic_components.cfg import parse_cfg
        params = parse_cfg(str(cfg), str(weights / "ditto_pytorch"))
        registrar, defaults = params[0], params[-1]
        self.detector_config = registrar["insightface_det_cfg"]
        paths = [Path(value) for settings in registrar.values() for key, value in settings.items()
                 if key.endswith("_path") and value]
        crop = {key: defaults[key] for key in ("max_size", "crop_scale", "crop_vx_ratio", "crop_vy_ratio",
                                                "crop_flag_do_rot", "smo_k_s")}
        self.workspace = workspace
        self.version = fingerprint("ditto-v04-face-check-v2" + json.dumps(crop, sort_keys=True), sorted(paths))
        try:
            self.model = load_model()
        except (RuntimeError, AttributeError) as error:
            raise RuntimeError(f"Ditto model load failed under {weights}. Check the TensorRT "
                               f"engine versions and GPU compatibility: {error}") from error
        self.details = {"hubert_device": hubert_device}

        class AvatarRTDitto(DittoReal):
            def _make_feat_fn(self):
                from avatars.audio_features.pcm import make_ditto_feat_fn
                path = weights / "ditto_pytorch/aux_models/hubert_streaming_fix_kv.onnx"
                return make_ditto_feat_fn(str(path), device=hubert_device)

            def _next_frame_index(self):
                return source_index(self._gen_frame_idx, self.n_frames)

        self.real = AvatarRTDitto

        self.options = SimpleNamespace(fps=25, sessionid=0, tts="", transport="", batch_size=10,
                                       l=0, r=0, avatar_id="")
        self.apply_portrait(self.prepare_portrait(video))

        # Construct the TensorRT lane before advertising readiness.
        self.open(0).close()

    def prepare_portrait(self, video, *, rebuild=False, progress=None):
        from avatars.ditto.genavatar import generate_avatar
        from avatars.ditto_avatar import load_avatar

        avatar_id = "portrait-" + fingerprint(self.version, [video])[:24]
        marker = self.workspace / "data/avatars" / avatar_id / "ditto.json"
        if rebuild:
            discard_cached_portrait(marker.parent)
        if not marker.exists():
            from core.aux_models.insightface_det import InsightFaceDet
            detect = InsightFaceDet(**self.detector_config)
            cap = cv2.VideoCapture(str(video))
            try:
                count = 0
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    count += 1
                    if progress:
                        progress("检测人脸", count, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
                    boxes, _ = detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    if len(boxes) != 1:
                        raise ValueError(f"第 {count} 帧需要一张正脸，检测到 {len(boxes)} 张")
                if not count:
                    raise ValueError("无法读取人物视频")
            finally:
                cap.release()
            parent = marker.parent.parent
            parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=parent) as stage:
                prepared = generate_avatar(str(video), avatar_id, save_path=stage,
                                           progress_callback=(lambda n: progress("生成人物素材", n, 100)) if progress else None)
                Path(prepared).rename(marker.parent)
        payload = load_avatar(avatar_id)
        if not len(payload[1]):
            raise ValueError("人物缓存没有待机帧")
        return avatar_id, payload, [encode_jpeg(frame) for frame in payload[1]]

    def apply_portrait(self, portrait):
        self.avatar_id, self.payload, self.idle = portrait
        self.options.avatar_id = self.avatar_id

    def open(self, start):
        session = self.real(self.options, self.model, self.payload)
        if session.infer_pipeline is None:
            raise RuntimeError("Ditto requires the batched TensorRT decoder")
        session._gen_frame_idx = start
        return Phrase(session)


class Phrase:
    def __init__(self, session):
        self.session = session
        self.resampler = soxr.ResampleStream(RATE, 16000, 1, dtype="float32")
        self.audio = np.zeros(1920, dtype=np.float32)  # three 40 ms left-context rows
        self.size = self.emitted = 0

    def close(self):
        if self.session.infer_pipeline is not None:
            self.session.infer_pipeline.stop()
            self.session.infer_pipeline = None
        self.session.asr.parent = None

    def push(self, pcm, final):
        self.size += len(pcm)
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        self.audio = np.concatenate((self.audio, self.resampler.resample_chunk(samples, last=final)))
        total = (self.size + MEDIA_FRAME_BYTES - 1) // MEDIA_FRAME_BYTES
        # Two adjacent HuBERT windows produce the ten rows expected by the TRT batch.
        required = 6480 + 3200
        while self.emitted < total and (len(self.audio) >= required or final):
            window = self.audio[:required]
            if len(window) < required:
                window = np.pad(window, (0, required - len(window)))
            features = np.concatenate([self.session.asr.feat_fn(window[i:i+6480]) for i in (0, 3200)])
            content = window[1920:8320].reshape(10, 640)
            loudness = np.sqrt(np.mean(content ** 2, axis=1)).tolist()
            pipe = self.session.infer_pipeline
            token = pipe.submit(self.emitted, 10, (features, [None] * 10, loudness))
            faces = pipe.result(token)
            if len(faces) != 10 or len(self.session._batch_looks) != 10:
                raise ValueError("Ditto returned an incomplete batch")
            keep = min(10, total - self.emitted)
            for i, (face, source) in enumerate(zip(faces, self.session._batch_looks)):
                frame = self.session.paste_back_frame(face, source)
                if i < keep:
                    self.emitted += 1
                    yield encode_jpeg(frame)
            self.audio = self.audio[6400:]
