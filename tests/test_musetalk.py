from importlib.util import find_spec
from unittest import TestCase, skipUnless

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
