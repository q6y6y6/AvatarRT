from importlib.util import find_spec
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import numpy as np


@skipUnless(find_spec("torch") and find_spec("cv2"), "requires avatar dependencies")
class DittoDecodeTests(TestCase):
    def test_yields_each_group_before_computing_the_next_and_preserves_tail(self):
        import torch
        from avatarrt.adapters.avatar.ditto import renderer

        calls = []
        feature = torch.zeros(1).expand(256, 64, 64)

        class Warp:
            def run_batch_dev(self, chains):
                calls.append([index for index, _, _ in chains])
                return [feature] * len(chains)

        decoder = Mock(batch=5, side_effect=lambda x: torch.zeros(len(x), 3, 2, 2))
        phrase = renderer.Phrase.__new__(renderer.Phrase)
        phrase.engine = SimpleNamespace(warp=Warp(), decoder=decoder, putback=lambda src, patch, matrix: src)
        indices = [2, 3, 4, 3, 2, 1, 0, 1]
        phrase.portrait = dict(img_rgb_lst=[np.full((2, 2, 3), i, np.uint8) for i in range(5)],
                               M_c2o_lst=[None] * 5)
        with patch.object(renderer, "encode_jpeg", lambda bgr: int(bgr[0, 0, 0])):
            frames = phrase.render_frames([(i, None, None) for i in indices])
            self.assertEqual(next(frames), indices[0])
            self.assertEqual(calls, [indices[:5]])
            self.assertEqual(list(frames), indices[1:])
            self.assertEqual(calls, [indices[:5], indices[5:]])

    def test_build_decoder_only_preserves_existing_warp_and_other_batch(self):
        import sys
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from avatarrt.adapters.avatar.ditto import build_engines

        with TemporaryDirectory() as directory:
            root = Path(directory)
            default = root / "warp_b10_engines/decoder_b10_fp16.engine"
            default.parent.mkdir()
            default.write_bytes(b"original")
            def export(weights, staging, batch):
                self.assertEqual((weights, batch), (root.resolve(), 5))
                (staging / "decoder_b5.onnx").write_bytes(b"graph")

            with patch.object(sys, "argv", ["build_engines", "--models", directory, "--decoder-only", "5"]), \
                 patch.object(build_engines, "export_decoder", export), \
                 patch.object(build_engines, "build_engine", lambda p: p.read_bytes() + b"-engine"):
                build_engines.main()
            self.assertEqual(default.read_bytes(), b"original")
            self.assertEqual((root / "warp_b5_engines/decoder_b5_fp16.engine").read_bytes(), b"graph-engine")
            self.assertFalse((root / "warp_hybrid_engines").exists())
