"""Shared CPU face detector for preparing Wav2Lip and MuseTalk portraits."""
import numpy as np
import torch

from .boxes import batch_decode, nms
from .network import s3fd


class SFDDetector:
    def __init__(self, weights):
        self.model = s3fd().eval()
        self.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))

    @torch.inference_mode()
    def detect_from_batch(self, images):
        # Keep the RGB channel order used by the original portrait pipeline.
        centered = images - np.array([104, 117, 123])
        outputs = self.model(torch.from_numpy(centered.transpose(0, 3, 1, 2)).float())
        candidates = []
        for level, (classes, locations) in enumerate(zip(outputs[::2], outputs[1::2], strict=True)):
            scores = classes.softmax(dim=1)[:, 1]
            stride = 2 ** (level + 2)
            for _, row, col in zip(*np.where(scores > 0.05), strict=True):
                anchors = torch.tensor([[[(col + 0.5) * stride, (row + 0.5) * stride,
                                          4 * stride, 4 * stride]]])
                offsets = locations[:, :, row, col].unsqueeze(1)
                boxes = batch_decode(offsets, anchors, [0.1, 0.2])[:, 0]
                candidates.append(torch.cat((boxes, scores[:, row, col, None]), dim=1).numpy())

        if not candidates:
            return [[] for _ in images]
        by_image = np.stack(candidates, axis=1)
        return [[boxes[index] for index in nms(boxes, 0.3) if boxes[index, -1] > 0.5]
                for boxes in by_image]
