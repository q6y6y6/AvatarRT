"""Prepare source frames and composite a model patch into its face box."""
from contextlib import contextmanager
import fcntl
import hashlib
import shutil

import cv2
import numpy as np

from ..contracts import AVATAR_FPS, InvalidMedia
from .frames import encode_jpeg


def cache_video(path, directory, progress=None):
    video = cv2.VideoCapture(str(path))
    count = 0
    try:
        if abs(video.get(cv2.CAP_PROP_FPS) - AVATAR_FPS) > 0.1:
            raise ValueError("人物视频需要 25 fps")
        while True:
            ok, frame = video.read()
            if not ok:
                break
            height, width = frame.shape[:2]
            scale = min(1280 / width, 720 / height, 1)
            if scale < 1:
                frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            (directory / f"{count}.jpg").write_bytes(encode_jpeg(frame))
            count += 1
            if progress:
                progress("解码视频", count, int(video.get(cv2.CAP_PROP_FRAME_COUNT)))
    finally:
        video.release()
    if not count:
        raise ValueError(f"无法解码人物视频：{path}")
    return count


def confirmed_faces(detector, rgb, candidates):
    if len(candidates) < 2 or max(box[4] for box in candidates) < 0.9:
        return candidates
    confirmed = []
    for box in candidates:
        x1, y1, x2, y2, score = box
        size = max(x2 - x1, y2 - y1)
        if score < 0.9 and 0 < size < 24:
            # Recheck weak, tiny proposals at a scale that resolves facial features.
            height, width = rgb.shape[:2]
            left, right = np.clip([int(x1 - size), int(x2 + size + 1)], 0, width)
            top, bottom = np.clip([int(y1 - size), int(y2 + size + 1)], 0, height)
            crop = rgb[top:bottom, left:right]
            if crop.size:
                enlarged = cv2.resize(crop, None, fx=4, fy=4)
                if not len(detector.detect_from_batch(enlarged[None])[0]):
                    continue
        confirmed.append(box)
    return confirmed


def detect_faces(detector, count, read_frame, progress=None):
    boxes = []
    for start in range(0, count, 4):
        batch = range(start, min(start + 4, count))
        rgb = np.stack([read_frame(i)[:, :, ::-1] for i in batch])
        height, width = rgb.shape[1:3]
        if progress:
            progress("检测人脸", start + 1, count)
        for frame, candidates in zip(rgb, detector.detect_from_batch(rgb), strict=True):
            candidates = confirmed_faces(detector, frame, candidates)
            if len(candidates) != 1:
                raise InvalidMedia(f"第 {len(boxes) + 1} 帧需要一张正脸，检测到 {len(candidates)} 张")
            x1, y1, x2, y2 = map(int, candidates[0][:4])
            boxes.append((max(0, x1), max(0, y1), min(width, x2), min(height, y2 + 10)))
    return [np.rint(np.mean(boxes[max(0, i - 2):i + 3], axis=0)).astype(int)
              for i in range(len(boxes))]


def composite(frame, box, patch):
    x1, y1, x2, y2 = box
    area = frame[y1:y2, x1:x2]
    height, width = area.shape[:2]
    replacement = cv2.resize(patch, (width, height))
    y, x = np.ogrid[:height, :width]
    edge = np.minimum(np.minimum(x, width - 1 - x),
                      np.minimum(y - height * 0.4, height - 1 - y))
    blend = np.clip(edge / 8, 0, 1).astype(np.float32)[..., None]
    area[:] = np.rint(replacement * blend + area * (1 - blend)).astype(np.uint8)
    return frame


def fingerprint(version, files):
    digest = hashlib.sha256(version.encode())
    for path in files:
        with path.open("rb") as handle:
            digest.update(hashlib.file_digest(handle, "sha256").digest())
    return digest.hexdigest()


@contextmanager
def prepare_cache(directory, rebuild):
    """Serialize publication and reclaim a prior worker's interrupted build."""
    directory.parent.mkdir(parents=True, exist_ok=True)
    staging = directory.with_name(f".{directory.name}.preparing")
    with directory.with_name(f".{directory.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if staging.exists():
            shutil.rmtree(staging)
        if rebuild and directory.exists():
            shutil.rmtree(directory)
        if directory.exists():
            yield None
            return
        staging.mkdir()
        try:
            yield staging
        finally:
            shutil.rmtree(staging)
