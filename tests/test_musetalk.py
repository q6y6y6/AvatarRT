from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import numpy as np

from avatarrt.adapters.contracts import MEDIA_FRAME_BYTES


@skipUnless(find_spec("torch") and find_spec("cv2"), "requires avatar dependencies")
class MuseTalkStreamingTests(TestCase):
    def test_whisper_rows_are_centered_on_each_video_frame(self):
        from avatarrt.adapters.avatar.musetalk.renderer import whisper_windows

        import torch
        rows = torch.arange(24)[:, None, None].expand(24, 5, 384)
        windows = whisper_windows(rows, 4, 4)
        for i, window in enumerate(windows):
            np.testing.assert_array_equal(window[::5, 0], np.arange(4 + 2*i, 14 + 2*i))

    @skipUnless(find_spec("transformers"), "requires a Whisper feature extractor")
    def test_short_stft_preserves_the_full_whisper_window_including_its_tail(self):
        import torch
        from transformers import WhisperFeatureExtractor
        from avatarrt.adapters.avatar.musetalk.models import WhisperFeatures

        whisper = WhisperFeatures.__new__(WhisperFeatures)
        whisper.extractor = WhisperFeatureExtractor()
        samples = np.random.default_rng(12).uniform(-0.4, 0.4, 7680).astype(np.float32)
        impulse = np.zeros_like(samples)
        impulse[-1] = 1
        for window in (samples, np.zeros_like(samples), impulse):
            full = whisper.extractor(window, sampling_rate=16000, return_tensors="pt").input_features
            torch.testing.assert_close(whisper.extract(window, compact=True), full, rtol=0, atol=2e-5)

    def test_fixed_graph_updates_the_portrait_and_does_not_emit_padded_tails(self):
        import torch
        from avatarrt.adapters.avatar.musetalk import renderer

        model = renderer.MuseTalk.__new__(renderer.MuseTalk)
        model.idle = [bytes(1)] * 3
        model.boxes = [None] * 3
        model.graph_mel = torch.zeros(1)
        model.graph_latent = torch.zeros(4)
        model.graph_output = model.graph_latent
        model.graph = Mock()
        model._mel = Mock(return_value=torch.ones(1))
        model.vae = Mock()
        model.vae.decode_latents.side_effect = lambda output: output.tolist()
        with (patch.object(renderer.cv2, "imdecode"),
              patch.object(renderer, "composite", side_effect=lambda frame, box, image: image),
              patch.object(renderer, "encode_jpeg", side_effect=int)):
            model.latents = torch.tensor([1, 2, 3])
            self.assertEqual(model.batch(b"", 0, 4), [1, 2, 3, 2])
            model.latents = torch.tensor([5, 6, 7])
            self.assertEqual(model.batch(b"", 1, 2), [6, 7])
            self.assertEqual(model.graph_latent.tolist(), [6, 7, 7, 7])
        self.assertEqual(model.graph.replay.call_count, 2)

    def test_partial_batch_flushes_only_real_frames(self):
        from avatarrt.adapters.avatar.musetalk.renderer import Phrase

        class Renderer:
            def batch(self, window, start, count):
                self.last_window = window
                return range(start, start + count)

        model = Renderer()
        phrase = Phrase(model, 7)
        self.assertEqual(list(phrase.push(bytes(7 * MEDIA_FRAME_BYTES), False)), [])
        self.assertEqual(list(phrase.push(bytes(MEDIA_FRAME_BYTES + 2), False)), list(range(7, 11)))
        self.assertEqual(list(phrase.push(b"", True)), list(range(11, 16)))
        self.assertEqual(len(model.last_window), 12 * MEDIA_FRAME_BYTES)
        self.assertEqual(list(phrase.push(b"", True)), [])

    def test_decoder_uses_engine_for_full_batches_and_falls_back_after_failure(self):
        import torch
        from types import SimpleNamespace
        from avatarrt.adapters.avatar.musetalk.models import VAE

        vae = VAE.__new__(VAE)
        vae.scale = 0.5
        vae.model = Mock()
        vae.model.decode.side_effect = lambda x: SimpleNamespace(sample=x)
        fast = vae.decoder = Mock(side_effect=[torch.ones(4, 3, 2, 2), RuntimeError("engine failed")])
        zeros = torch.zeros(4, 3, 2, 2)
        self.assertTrue((vae.decode_latents(zeros) == 255).all())
        self.assertTrue((vae.decode_latents(zeros[:1]) == 128).all())
        with self.assertLogs("avatarrt.adapters.avatar.musetalk.models", level="WARNING"):
            self.assertTrue((vae.decode_latents(zeros) == 128).all())
        self.assertTrue((vae.decode_latents(zeros) == 128).all())
        self.assertIsNone(vae.decoder)
        self.assertEqual(fast.call_count, 2)
        self.assertEqual(vae.model.decode.call_count, 3)
