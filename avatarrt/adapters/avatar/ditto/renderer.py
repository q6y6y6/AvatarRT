"""Ditto portrait preparation and incremental TensorRT rendering."""
from copy import copy
import json
import pickle
from pathlib import Path

import cv2
import numpy as np
import soxr
import torch

from ...contracts import AVATAR_FPS, MEDIA_FRAME_BYTES, RATE, InvalidMedia
from ..frames import encode_jpeg, source_index
from ..portrait import fingerprint, prepare_cache
from ._vendor.core.atomic_components.audio2motion import Audio2Motion
from ._vendor.core.atomic_components.cfg import parse_cfg
from ._vendor.core.atomic_components.condition_handler import ConditionHandler
from ._vendor.core.atomic_components.motion_stitch import MotionStitch
from .paste import PortraitPaste
from ._vendor.core.aux_models.hubert_stream import HubertStreaming
from ._vendor.trt_decode_batch import TRTDecodeBatch
from ._vendor.trt_warp_hybrid import TRTWarpHybrid

BATCH_SIZE = 10
FEATURE_SIZE = 1024
HUBERT_WINDOW = 6480


class Ditto:
    name = "ditto"

    def __init__(self, workspace, video, hubert_device, decoder_batch=BATCH_SIZE):
        if not torch.cuda.is_available():
            raise RuntimeError("Ditto requires a CUDA device")
        weights = workspace / "ditto-weights"
        config = weights / "ditto_cfg/v0.4_hubert_cfg_pytorch.pkl"
        models = weights / "ditto_pytorch"
        registrar, condition, motion, stitch, _, _, _, self.defaults = parse_cfg(str(config), str(models))
        # Keep the lightweight landmark models on CPU. Appearance and motion
        # extraction remain on CUDA, as in the reference deployment.
        for key, params in registrar.items():
            params["device"] = "cuda" if key in ("appearance_extractor_cfg", "motion_extractor_cfg") else "cpu"
        motion["device"] = "cuda"
        stitch["device"] = "cuda"
        engine = weights / "lmdm_v0.4_hubert_fp16_trt10.engine"
        if engine.is_file():
            motion["model_path"] = str(engine)
        self.registrar_config = registrar
        self.condition = ConditionHandler(**condition)
        self.motion = Audio2Motion(motion)
        self.stitch = MotionStitch(stitch)
        self.hubert = HubertStreaming(
            str(models / "aux_models/hubert_streaming_fix_kv.onnx"), device=hubert_device,
        )
        self.warp = TRTWarpHybrid(weights / "warp_hybrid_engines")
        self.decoder = TRTDecodeBatch(weights / f"warp_b{decoder_batch}_engines/decoder_b{decoder_batch}_fp16.engine")
        if self.warp.feature_edge != 64 or self.decoder.batch != decoder_batch:
            raise ValueError(f"Ditto needs 512-pixel warp engines and a {decoder_batch}-frame decoder")
        self.putback = PortraitPaste()
        self.details = {
            "decoder_batch": self.decoder.batch,
            "hubert_device": hubert_device,
            "motion_backend": self.motion.lmdm.model_type,
        }
        crop_keys = ("max_size", "crop_scale", "crop_vx_ratio", "crop_vy_ratio", "crop_flag_do_rot", "smo_k_s")
        config_paths = sorted({Path(path) for settings in registrar.values() for key, path in settings.items()
                               if key.endswith("_path") and path})
        self.crop = {key: self.defaults[key] for key in crop_keys}
        self.version = fingerprint("ditto-v04-registration-v3" + json.dumps(self.crop, sort_keys=True), config_paths)
        self.cache = workspace / "data/avatars"
        self.apply_portrait(self.prepare_portrait(video))
        # Check that audio features, keypoints and the TensorRT engines
        # interoperate before the service advertises readiness.
        phrase = self.open(0)
        list(phrase.push(bytes(2), True))

    def portrait_directory(self, video):
        return self.cache / ("portrait-" + fingerprint(self.version, [video])[:24])

    def load_portrait(self, video):
        return self.read_portrait(self.portrait_directory(video))

    def prepare_portrait(self, video, *, rebuild=False, progress=None):
        directory = self.portrait_directory(video)
        with prepare_cache(directory, rebuild) as staging:
            if staging is not None:
                from ._vendor.core.atomic_components.avatar_registrar import AvatarRegistrar, smooth_x_s_info_lst

                registrar = AvatarRegistrar(**self.registrar_config)
                capture = cv2.VideoCapture(str(video))
                try:
                    if abs(capture.get(cv2.CAP_PROP_FPS) - AVATAR_FPS) > 0.1:
                        raise ValueError("人物视频需要 25 fps")
                    count = 0
                    while True:
                        ok, frame = capture.read()
                        if not ok:
                            break
                        count += 1
                        boxes, _ = registrar.source2info.insightface_det(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                        if len(boxes) != 1:
                            raise InvalidMedia(f"第 {count} 帧需要一张正脸，检测到 {len(boxes)} 张")
                        if progress:
                            progress("检测人脸", count, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
                    if not count:
                        raise ValueError(f"无法解码人物视频：{video}")
                finally:
                    capture.release()

                opts = dict(self.crop)
                smoothing = opts.pop("smo_k_s")
                max_dim = opts.pop("max_size")
                info = registrar.register(str(video), max_dim=max_dim, n_frames=75, **opts)
                if len(info["x_s_info_lst"]) > 1 and smoothing > 1:
                    info["x_s_info_lst"] = smooth_x_s_info_lst(info["x_s_info_lst"], smo_k=smoothing)
                info["f_s_lst"] = [np.asarray(arr, dtype=np.float16).reshape(32, 16, 64, 64)
                                   for arr in info["f_s_lst"]]
                prepared = staging / "portrait"
                prepared.mkdir()
                with (prepared / "portrait.pkl").open("wb") as output:
                    pickle.dump(info, output, protocol=pickle.HIGHEST_PROTOCOL)
                prepared.rename(directory)
        return self.read_portrait(directory)

    @staticmethod
    def read_portrait(directory):
        with (directory / "portrait.pkl").open("rb") as saved:
            info = pickle.load(saved)
        idle = [encode_jpeg(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)) for rgb in info["img_rgb_lst"]]
        if not idle:
            raise ValueError("人物缓存没有待机帧")
        return directory.name, info, idle

    def apply_portrait(self, portrait):
        self.avatar_id, self.portrait, self.idle = portrait

    def open(self, start):
        return Phrase(self, start)


class Phrase:
    def __init__(self, engine, start):
        self.engine = engine
        self.portrait = engine.portrait
        self.start = start
        self.resampler = soxr.ResampleStream(RATE, 16000, 1, dtype="float32")
        self.audio = np.zeros(1920, dtype=np.float32)
        self.size = self.emitted = self.position = 0
        self.motion = copy(engine.motion)
        self.stitch = copy(engine.stitch)
        self.condition = copy(engine.condition)
        options = engine.defaults
        self.condition.setup(self.portrait, options["emo"], eye_f0_mode=options["eye_f0_mode"], ch_info=self.portrait)
        self.motion.setup(
            self.condition.x_s_info_0, overlap_v2=70, sampling_timesteps=5, online_mode=True,
            **{key: options[key] for key in ("fix_kp_cond", "fix_kp_cond_dim", "v_min_max_for_clip", "smo_k_d")},
        )
        self.stitch.setup(
            is_image_flag=self.portrait["is_image_flag"], x_s_info=self.portrait["x_s_info_lst"][0],
            **{key: options[key] for key in ("use_d_keys", "relative_d", "drive_eye", "delta_eye_arr",
                                            "delta_eye_open_n", "fade_out_keys", "fade_type",
                                            "flag_stitching", "overall_ctrl_info")},
        )
        self.features = np.zeros((self.motion.seq_frames, FEATURE_SIZE), dtype=np.float32)
        self.motion_sequence = None
        self.next_motion = 0
        engine.warp.prime_f_s(self.portrait["f_s_lst"], key=(engine.avatar_id, id(self.portrait)))

    def advance_motion(self, features):
        condition = self.condition(features, self.position)[None]
        self.motion_sequence = self.motion(condition, self.motion_sequence)
        self.position += BATCH_SIZE

    def render(self, features, keep):
        if self.motion_sequence is None:
            self.advance_motion(self.features)
            self.stitch.d0 = self.motion.cvt_fmt(self.motion_sequence[:, :1])[0]
            self.next_motion = self.motion_sequence.shape[1] - self.motion.fuse_length
        self.features = np.concatenate((self.features[BATCH_SIZE:], features))
        self.advance_motion(self.features)
        end = self.next_motion + BATCH_SIZE
        motion = self.motion.cvt_fmt(self.motion_sequence[:, self.next_motion:end])
        self.next_motion = end
        if self.motion_sequence.shape[1] > 2 * self.motion.seq_frames:
            self.motion_sequence = self.motion_sequence[:, BATCH_SIZE:]
            self.next_motion -= BATCH_SIZE
        count = len(self.portrait["x_s_info_lst"])
        indices = [source_index(self.start + self.emitted + i, count) for i in range(keep)]
        chains = [(index, *self.stitch(self.portrait["x_s_info_lst"][index], pose))
                  for index, pose in zip(indices, motion[:keep], strict=True)]
        yield from self.render_frames(chains)

    def render_frames(self, chains):
        group = self.engine.decoder.batch
        for first in range(0, len(chains), group):
            chunk = chains[first:first + group]
            warped = torch.stack(self.engine.warp.run_batch_dev(chunk)).reshape(-1, 256, 64, 64)
            patches = self.engine.decoder(warped).permute(0, 2, 3, 1).clamp(0, 1).mul(255).round().byte().cpu().numpy()
            for (index, _, _), patch in zip(chunk, patches, strict=True):
                frame = self.engine.putback(self.portrait["img_rgb_lst"][index], patch, self.portrait["M_c2o_lst"][index])
                yield encode_jpeg(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

    def push(self, pcm, final):
        self.size += len(pcm)
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        self.audio = np.concatenate((self.audio, self.resampler.resample_chunk(samples, last=final)))
        total = (self.size + MEDIA_FRAME_BYTES - 1) // MEDIA_FRAME_BYTES
        required = HUBERT_WINDOW + 3200
        while self.emitted < total and (len(self.audio) >= required or final):
            window = self.audio[:required]
            if len(window) < required:
                window = np.pad(window, (0, required - len(window)))
            rows = [self.engine.hubert(window[i:i + HUBERT_WINDOW])[-14:-4].reshape(5, 2, FEATURE_SIZE).mean(1)
                    for i in (0, 3200)]
            keep = min(BATCH_SIZE, total - self.emitted)
            yield from self.render(np.concatenate(rows), keep)
            self.emitted += keep
            self.audio = self.audio[6400:]

    def close(self):
        # The phrase owns its audio and motion state. Engines retain only their
        # reusable buffers and the current portrait's staged features.
        pass
