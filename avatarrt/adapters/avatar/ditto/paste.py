"""Composite a decoded Ditto face into its original RGB frame."""

import cv2
import numpy as np

from ._vendor.core.utils.get_mask import get_mask


MASK_CACHE_BYTES = 32 << 20


class PortraitPaste:
    def __init__(self):
        self.mask = get_mask(512, 512)[:, :, 0]
        self.cache = {}
        self.cache_bytes = 0

    def __call__(self, source, patch, transform):
        h, w = source.shape[:2]
        matrix = np.ascontiguousarray(transform[:2])
        key = (h, w, matrix.dtype.str, matrix.tobytes())
        item = self.cache.get(key)
        if item is None:
            full = cv2.warpAffine(self.mask, matrix, (w, h))
            x, y, bw, bh = cv2.boundingRect((full > 0).astype(np.uint8))
            mask = full[y:y + bh, x:x + bw].copy()
            item = (x, y, mask)
            if 0 < mask.nbytes <= MASK_CACHE_BYTES:
                while self.cache and self.cache_bytes + mask.nbytes > MASK_CACHE_BYTES:
                    self.cache_bytes -= self.cache.pop(next(iter(self.cache)))[2].nbytes
                self.cache[key] = item
                self.cache_bytes += mask.nbytes
        x, y, mask = item
        result = source.copy()
        if mask.size:
            bh, bw = mask.shape
            region = result[y:y + bh, x:x + bw]
            # Preserve the original sampling grid, including subpixel offsets.
            rendered = cv2.warpAffine(patch, matrix, (w, h))[y:y + bh, x:x + bw]
            cv2.blendLinear(rendered, region, mask, 1 - mask, dst=region)
        return result
