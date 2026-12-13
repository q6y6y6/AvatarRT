"""MuseTalk 1.5 inference and portrait preparation."""
import json
from copy import copy

import cv2
import numpy as np
import soxr
import torch

from ...contracts import MEDIA_FRAME_BYTES, RATE
from ..frames import encode_jpeg, source_index
from ..portrait import cache_video, composite, detect_faces, fingerprint, prepare_cache
from ..sfd import SFDDetector
from .decoder import load_decoder
from .models import PositionalEncoding, VAE, WhisperFeatures, load_unet


def whisper_windows(features, start, count):
    # The streaming UNet consumes ten Whisper rows, starting 80 ms before the frame.
    return torch.stack([
        features[2 * i - 4:2 * i + 6].reshape(-1, 384) for i in range(start, start + count)
    ])


class MuseTalk:
    name = "musetalk"

    @property
    def details(self):
        return {"version": "1.5", "cuda_graph": self.graph is not None,
                "vae_decoder": "tensorrt" if self.vae.decoder else "pytorch"}

    def __init__(self, models, video, detector, cache):
        if not torch.cuda.is_available():
            raise RuntimeError("MuseTalk requires a CUDA device")
        vae_dir = models / "sd-vae"
        weights = vae_dir / "diffusion_pytorch_model.safetensors"
        if not weights.exists():
            weights = weights.with_suffix(".bin")
        self.version = fingerprint("musetalk-v15-sfd-pad10-smooth5-256-v1", [detector, vae_dir / "config.json", weights])
        self.detector = detector
        self.cache = cache
        self.vae = VAE(vae_dir)
        if (cache / "engines").is_dir():
            self.vae.decoder = load_decoder(vae_dir, cache / "engines")
        self.apply_portrait(self.prepare_portrait(video))
        self.unet = load_unet(models / "musetalkV15")
        self.position = PositionalEncoding().half().cuda()
        self.timestep = torch.tensor([0], device="cuda")
        self.whisper = WhisperFeatures(models / "whisper")
        self.graph = None

    def portrait_directory(self, video):
        return self.cache / fingerprint(self.version, [video])

    def load_portrait(self, video):
        return self.read_portrait(self.portrait_directory(video))

    def prepare_portrait(self, video, *, rebuild=False, progress=None):
        directory = self.portrait_directory(video)
        with prepare_cache(directory, rebuild) as stage:
            if stage is not None:
                prepared = stage / "portrait"
                prepared.mkdir()
                count = cache_video(video, prepared, progress)

                def read(index):
                    return cv2.imread(str(prepared / f"{index}.jpg"))

                boxes = detect_faces(SFDDetector(self.detector), count, read, progress)
                latents = []
                for i, (x1, y1, x2, y2) in enumerate(boxes):
                    crop = cv2.resize(read(i)[y1:y2, x1:x2], (256, 256), interpolation=cv2.INTER_LANCZOS4)
                    if progress:
                        progress("编码人物", i + 1, count)
                    latents.append(self.vae.get_latents_for_unet(crop).detach().cpu())
                torch.save(torch.cat(latents), prepared / "latents.pt")
                (prepared / "boxes.json").write_text(json.dumps(np.asarray(boxes).tolist()))
                prepared.rename(directory)
        return self.read_portrait(directory)

    @staticmethod
    def read_portrait(directory):
        boxes = json.loads((directory / "boxes.json").read_text())
        idle = [(directory / f"{i}.jpg").read_bytes() for i in range(len(boxes))]
        latents = torch.load(directory / "latents.pt", map_location="cpu", weights_only=True)
        if not idle or len(latents) != len(boxes) or not all(frame.startswith(b"\xff\xd8") and
                                                              frame.endswith(b"\xff\xd9") for frame in idle):
            raise ValueError("人物缓存不完整，请重试准备")
        return directory.name, boxes, idle, latents

    def apply_portrait(self, portrait):
        self.avatar_id, self.boxes, self.idle, self.latents = portrait

    def open(self, start):
        return Phrase(copy(self), start)

    def _mel(self, pcm, compact):
        audio = np.frombuffer(pcm, "<i2").astype(np.float32) / 32768
        return self.whisper.extract(soxr.resample(audio, RATE, 16000), compact=compact)

    def _denoise(self, mel, latent):
        count = len(latent)
        features = self.whisper.encode(mel, 12 + 2 * count)
        context = self.position(whisper_windows(features, 4, count))
        return self.unet(latent, self.timestep, encoder_hidden_states=context).sample

    @torch.inference_mode()
    def warmup(self, cuda_graph):
        pcm = bytes(12 * MEDIA_FRAME_BYTES)
        if cuda_graph:
            # Replay is serialized by the phrase worker. Only the reusable model
            # and buffers are captured, never a reference to the active portrait.
            self.unet.to(memory_format=torch.channels_last)
            self.graph_mel = self._mel(pcm, compact=True).half().cuda()
            self.graph_latent = self.latents[[0] * 4].half().cuda()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._denoise(self.graph_mel, self.graph_latent)
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.graph_output = self._denoise(self.graph_mel, self.graph_latent)
        self.batch(pcm, 0, 4)

    @torch.inference_mode()
    def batch(self, pcm, start, count):
        mel = self._mel(pcm, compact=self.graph is not None)
        indices = [source_index(start + i, len(self.idle)) for i in range(count)]
        if self.graph is None:
            latent = self.latents[indices].half().cuda()
            denoised = self._denoise(mel.half().cuda(), latent)
        else:
            # Fill a short final batch for the four-frame graph and VAE engine.
            self.graph_mel.copy_(mel.half())
            self.graph_latent.copy_(self.latents[indices + [indices[-1]] * (4 - count)].half())
            self.graph.replay()
            denoised = self.graph_output
        patches = self.vae.decode_latents(denoised)[:count]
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
