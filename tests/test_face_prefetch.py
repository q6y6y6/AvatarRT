from importlib.util import find_spec
from unittest import TestCase, skipUnless

import numpy as np

from avatarrt.adapters.avatar.wav2lip.features import PhraseFeatures
from avatarrt.adapters.contracts import MEDIA_FRAME_BYTES


class PhraseOpeningTests(TestCase):
    def test_opening_features_are_released_after_two_frames_or_short_final(self):
        class Renderer:
            def melspectrogram(self, samples):
                return np.zeros((80, len(samples) // 200 + 1))

            def batch(self, mel, start, frame, count, mel_start, opening_faces=None):
                return [opening_faces is not None] * count

        for frames in (1, 2, 11):
            for first_batch, steady in ((1, 4), (2, 4), (1, 2), (2, 2)):
                features = PhraseFeatures()
                features.opening_faces = object()
                features.push(bytes(MEDIA_FRAME_BYTES * frames - 2), True)
                batches = list(features.batches(Renderer(), 0, steady, True, first_batch))
                self.assertEqual(sum(batches, []), [i < 2 for i in range(frames)])
                self.assertIsNone(features.opening_faces)
                self.assertLessEqual(max(map(len, batches)), steady)


@skipUnless(find_spec("torch") and find_spec("cv2"), "requires the renderer environment")
class PrefetchTests(TestCase):
    def test_real_frame_order_and_decoder_skip_connections(self):
        import torch
        from torch import nn
        from avatarrt.adapters.avatar.wav2lip.worker import Wav2LipRenderer

        model = nn.Module()
        model.face_encoder_blocks = nn.ModuleList([nn.Conv2d(2, 3, 1), nn.Conv2d(3, 4, 1)])
        model.audio_encoder = nn.Conv2d(1, 2, 1)
        model.face_decoder_blocks = nn.ModuleList([nn.Conv2d(2, 2, 1), nn.Conv2d(6, 1, 1)])
        model.output_block = nn.Conv2d(4, 3, 1)
        r = Wav2LipRenderer.__new__(Wav2LipRenderer)
        r.model, r.frame_count = model.eval(), 3
        reads = []
        def read(index):
            reads.append(index)
            return torch.full((2, 1, 1), float(index))
        r.read_frame = read
        r.face_tensor = lambda frames, indices: torch.stack(frames)
        with torch.inference_mode():
            # Phase 2 crosses the turnaround of a three-frame clip.
            opening = r.opening_faces(2)
            self.assertEqual(reads, [2, 1])
            audio = torch.ones(2, 1, 1, 1)
            face = torch.stack([read(2), read(1)])
            parts = []
            for layer in model.face_encoder_blocks:
                face = layer(face)
                parts.append(face)
            expected = model.audio_encoder(audio)
            for layer in model.face_decoder_blocks:
                expected = torch.cat((layer(expected), parts.pop()), dim=1)
            expected = model.output_block(expected)
            for i, n in [(0, 2), (0, 1), (1, 1)]:
                actual = r.decode_faces(audio[i:i+n], opening, i, n)
                torch.testing.assert_close(actual, expected[i:i+n])
