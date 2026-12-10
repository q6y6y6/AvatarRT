"""MuseTalk 1.5 inference using the LiveTalking model loaders."""
import json
from copy import copy
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import soxr
import torch

from ...contracts import MEDIA_FRAME_BYTES, RATE
from ..frames import encode_jpeg, source_index
from ..portrait import cache_video, composite, detect_faces, fingerprint, discard_cached_portrait


def whisper_windows(features, start, count):
    # The streaming UNet consumes ten Whisper rows, starting 80 ms before the frame.
    return np.stack([features[2 * i - 4:2 * i + 6].reshape(-1, 384)
                     for i in range(start, start + count)])


class MuseTalk:
    name = "musetalk"
    details = {"version": "1.5"}

    def __init__(self, models, video, detector, cache):
        from avatars.musetalk.models.unet import PositionalEncoding, UNet
        from avatars.musetalk.models.vae import VAE
        from avatars.musetalk.whisper.audio2feature import Audio2Feature

        if not torch.cuda.is_available():
            raise RuntimeError("MuseTalk requires a CUDA device")
        vae_dir = models / "sd-vae"
        weights = vae_dir / "diffusion_pytorch_model.safetensors"
        if not weights.exists():
            weights = weights.with_suffix(".bin")
        self.version = fingerprint("musetalk-v15-sfd-pad10-smooth5-256-v1", [detector, vae_dir / "config.json", weights])
        self.detector = detector
        self.cache = cache
        self.vae = VAE(model_path=str(vae_dir), use_float16=True)
        self.apply_portrait(self.prepare_portrait(video))
        model_dir = models / "musetalkV15"
        self.unet = UNet(str(model_dir / "musetalk.json"), str(model_dir / "unet.pth"),
                         use_float16=True, device="cuda").model.eval()
        self.position = PositionalEncoding().half().cuda()
        self.timestep = torch.tensor([0], device="cuda")
        self.whisper = Audio2Feature(model_path=str(models / "whisper"))

    def prepare_portrait(self, video, *, rebuild=False, progress=None):
        from avatars.wav2lip.face_detection.detection.sfd.sfd_detector import SFDDetector

        avatar_id = fingerprint(self.version, [video])
        self.cache.mkdir(parents=True, exist_ok=True)
        directory = self.cache / avatar_id
        if rebuild:
            discard_cached_portrait(directory)
        if not directory.exists():
            with TemporaryDirectory(dir=self.cache) as stage:
                prepared = Path(stage) / "portrait"
                prepared.mkdir()
                count = cache_video(video, prepared, progress)

                def read(index):
                    return cv2.imread(str(prepared / f"{index}.jpg"))

                boxes = detect_faces(SFDDetector("cpu", path_to_detector=str(self.detector)), count, read, progress)
                latents = []
                for i, (x1, y1, x2, y2) in enumerate(boxes):
                    crop = cv2.resize(read(i)[y1:y2, x1:x2], (256, 256), interpolation=cv2.INTER_LANCZOS4)
                    if progress:
                        progress("编码人物", i + 1, count)
                    latents.append(self.vae.get_latents_for_unet(crop).detach().cpu())
                torch.save(torch.cat(latents), prepared / "latents.pt")
                (prepared / "boxes.json").write_text(json.dumps(np.asarray(boxes).tolist()))
                prepared.rename(directory)
        boxes = json.loads((directory / "boxes.json").read_text())
        idle = [(directory / f"{i}.jpg").read_bytes() for i in range(len(boxes))]
        latents = torch.load(directory / "latents.pt", map_location="cpu", weights_only=True)
        if not idle or len(latents) != len(boxes) or not all(frame.startswith(b"\xff\xd8") and
                                                              frame.endswith(b"\xff\xd9") for frame in idle):
            raise ValueError("人物缓存不完整，请重试准备")
        return avatar_id, boxes, idle, latents

    def apply_portrait(self, portrait):
        self.avatar_id, self.boxes, self.idle, self.latents = portrait

    def open(self, start):
        return Phrase(copy(self), start)

    @torch.inference_mode()
    def batch(self, pcm, start, count):
        audio = np.frombuffer(pcm, "<i2").astype(np.float32) / 32768
        features = self.whisper.audio2feat(soxr.resample(audio, RATE, 16000))
        context = self.position(torch.from_numpy(whisper_windows(features, 4, count)).half().cuda())
        indices = [source_index(start + i, len(self.idle)) for i in range(count)]
        latent = self.latents[indices].half().cuda()
        patches = self.vae.decode_latents(self.unet(latent, self.timestep, encoder_hidden_states=context).sample)
        result = []
        for index, patch in zip(indices, patches, strict=True):
            frame = cv2.imdecode(np.frombuffer(self.idle[index], np.uint8), cv2.IMREAD_COLOR)
            result.append(encode_jpeg(composite(frame, self.boxes[index], patch)))
        return result


class Phrase:
    def __init__(self, model, start):
        self.model = model
        self.phase = start
        self.history = bytes(4 * MEDIA_FRAME_BYTES)
        self.pending = bytearray()

    def push(self, pcm, final):
        self.pending.extend(pcm)
        # Four real future frames cover Whisper's ten 20 ms feature rows.
        while self.pending and (final or len(self.pending) >= 8 * MEDIA_FRAME_BYTES):
            count = min(4, (len(self.pending) + MEDIA_FRAME_BYTES - 1) // MEDIA_FRAME_BYTES)
            window = bytes(self.pending[:8 * MEDIA_FRAME_BYTES]).ljust(8 * MEDIA_FRAME_BYTES, b"\0")
            yield from self.model.batch(self.history + window, self.phase, count)
            size = count * MEDIA_FRAME_BYTES
            self.history = (self.history + window[:size])[-4 * MEDIA_FRAME_BYTES:]
            del self.pending[:size]
            self.phase += count

    def close(self):
        self.pending.clear()
