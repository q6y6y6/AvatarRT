import json
import sys
from contextlib import ExitStack
from time import perf_counter_ns
import cv2
import numpy as np
import soxr
import torch
from ..frames import encode_jpeg, source_index
from .features import MODEL_RATE
from ...contracts import AVATAR_FPS, MEDIA_FRAME_BYTES, RATE


BATCH_SIZE = 4


def cache_video(path, directory):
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
    finally:
        video.release()
    if not count:
        raise ValueError(f"无法解码人物视频：{path}")
    return count


def render_device(device, original):
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("当前进程无法访问 CUDA")
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    if original:
        return "cpu"
    raise RuntimeError("当前进程无法访问 Metal MPS，可在 NVIDIA 主机上指定 --device cuda")


class Wav2LipRenderer:
    def __init__(self, video, weights, engine_root, detector_weights, directory, original_root=None,
                 device="default", prefetch_face=False, frame_timings=None):
        if prefetch_face and original_root is not None:
            raise ValueError("--prefetch-face 仅支持 Wav2Lip256")
        self.avatar = video.name
        self.frame_timings = frame_timings
        self.prefetch_face = prefetch_face
        self.device = render_device(device, original_root is not None)
        self.face_size = 96 if original_root else 256
        for path in (video, weights, detector_weights):
            if not path.is_file():
                raise FileNotFoundError(path)
        if not (engine_root / "avatars" / "wav2lip" / "models").is_dir():
            raise ValueError(f"找不到 Wav2Lip256 模型源码：{engine_root}")

        sys.path.insert(0, str(engine_root.resolve()))
        from avatars.wav2lip.audio import melspectrogram
        from avatars.wav2lip.face_detection.detection.sfd.sfd_detector import SFDDetector

        if original_root is None:
            from avatars.wav2lip.models import Wav2Lip

            checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
            state = {key.removeprefix("module."): value for key, value in checkpoint["state_dict"].items()}
        else:
            if not (original_root / "models" / "wav2lip.py").is_file():
                raise ValueError(f"找不到原版 Wav2Lip 模型源码：{original_root}")
            sys.path.insert(0, str(original_root.resolve()))
            from models.wav2lip import Wav2Lip

            # The upstream SD-NOGAN release packages its weights in TorchScript.
            state = torch.jit.load(str(weights), map_location="cpu").state_dict()

        self.melspectrogram = melspectrogram
        self.directory = directory
        self.frame_count = cache_video(video, directory)
        self.boxes = self.detect_faces(SFDDetector(
            "cpu", path_to_detector=str(detector_weights)))

        self.model = Wav2Lip()
        self.model.load_state_dict(state)
        self.model = self.model.to(self.device).eval()
        self.batch(self.features(bytes(MEDIA_FRAME_BYTES * BATCH_SIZE)), 0, 0, BATCH_SIZE)

    def read_frame(self, index):
        frame = cv2.imread(str(self.directory / f"{index}.jpg"))
        if frame is None:
            raise ValueError(f"无法读取缓存帧 {index}")
        return frame

    def detect_faces(self, detector):
        boxes = []
        for start in range(0, self.frame_count, BATCH_SIZE):
            batch = range(start, min(start + BATCH_SIZE, self.frame_count))
            rgb = np.stack([self.read_frame(i)[:, :, ::-1] for i in batch])
            height, width = rgb.shape[1:3]
            for candidates in detector.detect_from_batch(rgb):
                if len(candidates) != 1:
                    raise ValueError(f"第 {len(boxes) + 1} 帧需要一张正脸，检测到 {len(candidates)} 张")
                x1, y1, x2, y2 = map(int, candidates[0][:4])
                boxes.append((max(0, x1), max(0, y1), min(width, x2), min(height, y2 + 10)))
        return [np.rint(np.mean(boxes[max(0, i - 2):i + 3], axis=0)).astype(int)
                  for i in range(len(boxes))]

    def face_tensor(self, frames, indices):
        faces = []
        for frame, index in zip(frames, indices, strict=True):
            x1, y1, x2, y2 = self.boxes[index]
            faces.append(cv2.resize(frame[y1:y2, x1:x2], (self.face_size, self.face_size)))
        faces = np.stack(faces)
        masked = faces.copy()
        masked[:, self.face_size // 2:] = 0
        model_input = np.concatenate((masked, faces), axis=3).transpose(0, 3, 1, 2)
        return torch.from_numpy(model_input.astype(np.float32) / 255).to(self.device)

    def frame_indices(self, start_frame, first, count):
        return [source_index(start_frame + pos, self.frame_count) for pos in range(first, first + count)]

    @torch.inference_mode()
    def opening_faces(self, start_frame, trace=None):
        if trace is not None:
            trace["prefetch_begin_ns"] = self.timing_point()
        indices = self.frame_indices(start_frame, 0, 2)
        x = self.face_tensor([self.read_frame(i) for i in indices], indices)
        if trace is not None:
            trace["prefetch_inputs_ns"] = self.timing_point()
        levels = []
        for block in self.model.face_encoder_blocks:
            x = block(x)
            levels.append(x)
        if trace is not None:
            trace["prefetch_end_ns"] = self.timing_point()
        return levels

    def decode_faces(self, audio, levels, first, count):
        x = self.model.audio_encoder(audio)
        for block, cached in zip(self.model.face_decoder_blocks, reversed(levels), strict=True):
            x = torch.cat((block(x), cached[first:first + count]), dim=1)
        return self.model.output_block(x)

    def features(self, pcm):
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        samples = soxr.resample(samples, RATE, MODEL_RATE)
        # The model needs a 16-column look-ahead window, including at the end of the phrase.
        return self.melspectrogram(np.pad(samples, (0, MODEL_RATE // 5))).astype(np.float32)

    def timing_point(self):
        if self.device == "cuda":
            torch.cuda.synchronize()
        elif self.device == "mps":
            torch.mps.synchronize()
        return perf_counter_ns()

    def profile_forward(self, trace, audio, frames, indices, opening_faces, first, count):
        # Hooks time the real forward path without reimplementing it in the probe.
        with ExitStack() as stack:
            stages = [(self.model.audio_encoder, self.model.audio_encoder, "audio"),
                      (self.model.face_decoder_blocks[0], self.model.output_block, "decoder")]
            if opening_faces is None:
                stages.append((self.model.face_encoder_blocks[0], self.model.face_encoder_blocks[-1], "face"))
            for begin, end, name in stages:
                def start_hook(_module, _args, key=name):
                    trace[key + "_begin_ns"] = self.timing_point()
                def end_hook(_module, _args, _output, key=name):
                    trace[key + "_end_ns"] = self.timing_point()
                stack.callback(begin.register_forward_pre_hook(start_hook).remove)
                stack.callback(end.register_forward_hook(end_hook).remove)
            if opening_faces is None:
                face = self.face_tensor(frames, indices)
                trace["inputs_ready_ns"] = self.timing_point()
                return self.model(audio, face)
            trace["inputs_ready_ns"] = self.timing_point()
            return self.decode_faces(audio, opening_faces, first, count)

    @torch.inference_mode()
    def batch(self, mel, start_frame, first, count, mel_start=0, opening_faces=None, trace=None):
        positions = range(first, first + count)
        indices = self.frame_indices(start_frame, first, count)
        columns = [position * 80 // AVATAR_FPS - mel_start for position in positions]
        windows = np.stack([mel[:, column:column + 16] for column in columns])
        timing = trace is not None
        if timing:
            trace = trace.copy()
            trace["frame_input_ns"] = perf_counter_ns()
        frames = [self.read_frame(index) for index in indices]
        if timing:
            trace["source_read_ns"] = perf_counter_ns()
        audio = torch.from_numpy(windows[:, None]).to(self.device)
        if timing:
            prediction = self.profile_forward(trace, audio, frames, indices, opening_faces, first, count)
        elif opening_faces is None:
            prediction = self.model(audio, self.face_tensor(frames, indices))
        else:
            prediction = self.decode_faces(audio, opening_faces, first, count)
        patches = prediction.permute(0, 2, 3, 1).mul(255).clamp(0, 255).byte().cpu().numpy()
        if timing:
            trace["patch_cpu_ns"] = perf_counter_ns()
        images = []
        for pos, (frame, index, patch) in enumerate(zip(frames, indices, patches, strict=True)):
            if timing and first + pos < 6:
                blend = perf_counter_ns()
                image = self.composite(frame, index, patch)
                jpeg = perf_counter_ns()
                images.append(encode_jpeg(image))
                self.frame_timings.write(json.dumps(dict(
                    trace, phase=start_frame, first=first, count=count, frame=first + pos, source=index,
                    blend_begin_ns=blend, jpeg_begin_ns=jpeg, ready_ns=perf_counter_ns(),
                )) + "\n")
            else:
                images.append(encode_jpeg(self.composite(frame, index, patch)))
        if timing:
            self.frame_timings.flush()
        return images

    def composite(self, frame, index, patch):
        x1, y1, x2, y2 = self.boxes[index]
        area = frame[y1:y2, x1:x2]
        height, width = area.shape[:2]
        replacement = cv2.resize(patch, (width, height))
        y, x = np.ogrid[:height, :width]
        edge = np.minimum(np.minimum(x, width - 1 - x),
                          np.minimum(y - height * 0.4, height - 1 - y))
        blend = np.clip(edge / 8, 0, 1).astype(np.float32)[..., None]
        area[:] = np.rint(replacement * blend + area * (1 - blend)).astype(np.uint8)
        return frame
