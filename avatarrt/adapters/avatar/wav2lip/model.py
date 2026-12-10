"""The inference topology and checkpoint names for the Wav2Lip256 variant."""
import torch
from torch import nn

from .layers import Conv2d, Conv2dTranspose


def residual_layers(channels, count):
    return [Conv2d(channels, channels, 3, 1, 1, residual=True) for _ in range(count)]


class Wav2Lip(nn.Module):
    def __init__(self):
        super().__init__()
        self.face_encoder_blocks = nn.ModuleList([nn.Sequential(Conv2d(6, 16, 7, 1, 3))])
        incoming = 16
        for channels, residuals in [(32, 2), (64, 3), (128, 2), (256, 2), (512, 1), (512, 1)]:
            self.face_encoder_blocks.append(nn.Sequential(
                Conv2d(incoming, channels, 3, 2, 1), *residual_layers(channels, residuals),
            ))
            incoming = channels
        self.face_encoder_blocks.append(nn.Sequential(Conv2d(512, 512, 4, 1, 0), Conv2d(512, 512, 1, 1, 0)))

        self.audio_encoder = nn.Sequential(
            Conv2d(1, 32, 3, 1, 1), *residual_layers(32, 2),
            Conv2d(32, 64, 3, (3, 1), 1), *residual_layers(64, 2),
            Conv2d(64, 128, 3, 3, 1), *residual_layers(128, 2),
            Conv2d(128, 256, 3, (3, 2), 1), *residual_layers(256, 1),
            Conv2d(256, 512, 3, 1, 0), Conv2d(512, 512, 1, 1, 0),
        )

        self.face_decoder_blocks = nn.ModuleList([
            nn.Sequential(Conv2d(512, 512, 1, 1, 0)),
            nn.Sequential(Conv2dTranspose(1024, 512, 4, 1, 0), *residual_layers(512, 1)),
        ])
        for inputs, channels, residuals in [
            (1024, 512, 1), (1024, 512, 2), (768, 384, 2),
            (512, 256, 2), (320, 128, 2), (160, 64, 2),
        ]:
            self.face_decoder_blocks.append(nn.Sequential(
                Conv2dTranspose(inputs, channels, 3, 2, 1, output_padding=1), *residual_layers(channels, residuals),
            ))
        self.output_block = nn.Sequential(Conv2d(80, 32, 3, 1, 1), nn.Conv2d(32, 3, 1), nn.Sigmoid())

    def forward(self, audio, face):
        skips = []
        for block in self.face_encoder_blocks:
            face = block(face)
            skips.append(face)
        features = self.audio_encoder(audio)
        for block, skip in zip(self.face_decoder_blocks, reversed(skips), strict=True):
            features = torch.cat((block(features), skip), dim=1)
        return self.output_block(features)
