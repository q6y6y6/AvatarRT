"""Load the MuseTalk 1.5 image and audio models from local checkpoints."""
import json
import logging
from math import log

import numpy as np
import torch
from torch import nn


class PositionalEncoding(nn.Module):
    def __init__(self, channels=384, length=5000):
        super().__init__()
        position = torch.arange(length, dtype=torch.float32)[:, None]
        frequency = torch.exp(torch.arange(0, channels, 2).float() * (-log(10000) / channels))
        phase = position * frequency
        table = torch.empty(length, channels)
        table[:, ::2] = phase.sin()
        table[:, 1::2] = phase.cos()
        self.register_buffer("table", table[None])

    def forward(self, features):
        return features + self.table[:, :features.shape[1]]


def load_unet(directory):
    from diffusers import UNet2DConditionModel

    model = UNet2DConditionModel(**json.loads((directory / "musetalk.json").read_text()))
    weights = torch.load(directory / "unet.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    return model.eval().to(device="cuda", dtype=torch.float16)


class VAE:
    def __init__(self, directory):
        from diffusers import AutoencoderKL

        self.model = AutoencoderKL.from_pretrained(directory, local_files_only=True).eval().to(
            device="cuda", dtype=torch.float16,
        )
        self.scale = self.model.config.scaling_factor
        self.decoder = None

    def get_latents_for_unet(self, bgr):
        rgb = torch.from_numpy(bgr[:, :, ::-1].copy()).permute(2, 0, 1) / 255
        visible = rgb.clone()
        visible[:, rgb.shape[1] // 2:] = 0
        # Encode separately to keep the sampling order used by existing portrait caches.
        with torch.no_grad():
            latents = []
            for image in (visible, rgb):
                image = (image - 0.5) / 0.5
                latent = self.model.encode(image[None].to(device="cuda", dtype=torch.float16)).latent_dist
                latents.append(self.scale * latent.sample())
        return torch.cat(latents, dim=1)

    def decode_latents(self, latents):
        scaled = (1 / self.scale) * latents
        if self.decoder is not None and len(latents) == 4:
            try:
                image = self.decoder(scaled)
            except RuntimeError as exc:
                logging.getLogger(__name__).warning("VAE 解码切回 PyTorch：%s", exc)
                self.decoder = None
                image = self.model.decode(scaled).sample
        else:
            image = self.model.decode(scaled).sample
        rgb = (image / 2 + 0.5).clamp(0, 1).detach().cpu().permute(0, 2, 3, 1).float().numpy()
        return np.rint(rgb * 255).astype(np.uint8)[..., ::-1]


class WhisperFeatures:
    def __init__(self, directory):
        from transformers import AutoFeatureExtractor, WhisperModel

        self.extractor = AutoFeatureExtractor.from_pretrained(directory, local_files_only=True)
        model = WhisperModel.from_pretrained(directory, local_files_only=True)
        self.encoder = model.encoder.eval().requires_grad_(False).to(device="cuda", dtype=torch.float16)

    def extract(self, samples, *, compact):
        # Whisper expects 30 s. The streaming window is 480 ms. Pad past the
        # final FFT, then repeat its silence column at the same log-mel floor.
        size = len(samples) + 2 * self.extractor.n_fft if compact else self.extractor.n_samples
        mel = self.extractor(samples, max_length=size, return_tensors="pt", sampling_rate=16000).input_features
        if compact:
            tail = mel[..., -1:].expand(-1, -1, self.extractor.nb_max_frames - mel.size(-1))
            mel = torch.cat((mel, tail), dim=-1)
        return mel

    def encode(self, features, rows):
        states = self.encoder(features, output_hidden_states=True).hidden_states
        return torch.stack([state[0, :rows] for state in states], dim=1)
