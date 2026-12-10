"""Shared video frame encoding and source timebase."""
from ..contracts import MAX_JPEG_BYTES


def source_index(phase, count):
    period = max(1, 2 * (count - 1))
    index = phase % period
    return min(index, period - index)


def encode_jpeg(frame):
    import cv2

    for quality in (85, 70, 50):
        encoded, image = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not encoded:
            raise RuntimeError("无法编码人物画面")
        if image.nbytes <= MAX_JPEG_BYTES:
            return image.tobytes()
    raise ValueError("人物画面超出 JPEG 大小限制")
