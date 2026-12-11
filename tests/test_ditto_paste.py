from importlib.util import find_spec
from unittest import TestCase, skipUnless

import numpy as np


@skipUnless(find_spec("cv2"), "requires OpenCV")
class DittoPasteTests(TestCase):
    def test_cached_paste_tracks_transform_and_preserves_source(self):
        from avatarrt.adapters.avatar.ditto.paste import PortraitPaste
        from avatarrt.adapters.avatar.ditto._vendor.core.atomic_components.putback import PutBackNumpy

        rng = np.random.default_rng(42)
        frame = rng.integers(0, 256, (240, 360, 3), dtype=np.uint8)
        original = frame.copy()
        patch = rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)
        paste, reference = PortraitPaste(), PutBackNumpy()
        for offset in (10, 10, -90, 400):
            transform = np.float32([[0.3, 0.02, offset], [-0.02, 0.3, 21.25]])
            got = paste(frame, patch, transform)
            expected = reference(frame, patch, transform)
            self.assertLessEqual(np.abs(got.astype(int) - expected).max(), 1)
        np.testing.assert_array_equal(frame, original)
