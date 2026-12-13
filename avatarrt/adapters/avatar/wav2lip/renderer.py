import json
from contextlib import ExitStack
from time import perf_counter_ns
import cv2
import numpy as np
import soxr
import torch
from ..portrait import cache_video, composite, detect_faces, fingerprint, prepare_cache
from ..frames import encode_jpeg, source_index
from ..sfd import SFDDetector
from .features import MODEL_RATE
from .spectrum import melspectrogram
from ...contracts import AVATAR_FPS, MEDIA_FRAME_BYTES, RATE


BATCH_SIZE = 4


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
    melspectrogram = staticmethod(melspectrogram)

    def __init__(self, video, weights, detector_weights, directory, variant=256,
                 device="default", prefetch_face=False, frame_timings=None, precision="fp32"):
        if precision not in ("fp32", "fp16"):
            raise ValueError("精度需要 fp32 或 fp16")
        if precision == "fp16" and (device != "cuda" or variant != 256):
            raise ValueError("半精度仅支持 CUDA 上的 Wav2Lip256")
        self.precision = precision
        self.dtype = torch.float16 if precision == "fp16" else torch.float32
        if prefetch_face and variant == 96:
            raise ValueError("--prefetch-face 仅支持 Wav2Lip256")
        self.avatar = video.name
        self.frame_timings = frame_timings
        self.prefetch_face = prefetch_face
        self.device = render_device(device, variant == 96)
        self.face_size = variant
        for path in (video, weights, detector_weights):
            if not path.is_file():
                raise FileNotFoundError(path)
        if variant == 96:
            # The official SD-NOGAN checkpoint includes the traced forward pass.
            model = torch.jit.load(str(weights), map_location="cpu")
        else:
            from .model import Wav2Lip

            model = Wav2Lip()
            checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
            state = {key.removeprefix("module."): value for key, value in checkpoint["state_dict"].items()}
            model.load_state_dict(state)

        self.version = fingerprint("wav2lip-sfd-smooth5-pad10-v1", [detector_weights])
        self.detector_weights = detector_weights
        self.cache = directory
        self.apply_portrait(self.prepare_portrait(video))

        model.eval()
        if self.dtype == torch.float16:
            from .layers import fuse_batch_norm

            # Fold in FP32 before reducing precision, including transposed convolutions.
            fuse_batch_norm(model)
            self.model = model.to(self.device, dtype=self.dtype, memory_format=torch.channels_last)
        else:
            self.model = model.to(self.device)

    def warmup(self):
        self.batch(self.features(bytes(MEDIA_FRAME_BYTES * BATCH_SIZE)), 0, 0, BATCH_SIZE)

    def portrait_directory(self, video):
        return self.cache / fingerprint(self.version, [video])

    def prepare_portrait(self, video, *, rebuild=False, progress=None):
        directory = self.portrait_directory(video)
        with prepare_cache(directory, rebuild) as staging:
            if staging is not None:
                prepared = staging / "frames"
                prepared.mkdir()
                count = cache_video(video, prepared, progress)
                boxes = detect_faces(SFDDetector(self.detector_weights),
                                     count, lambda i: cv2.imread(str(prepared / f"{i}.jpg")), progress)
                (prepared / "boxes.json").write_text(json.dumps(np.asarray(boxes).tolist()))
                prepared.rename(directory)
        return self.read_frames(video.name, directory)

    def load_portrait(self, video):
        return self.read_frames(video.name, self.portrait_directory(video))

    @staticmethod
    def read_frames(name, directory):
        boxes = json.loads((directory / "boxes.json").read_text())
        if not boxes or not all((directory / f"{i}.jpg").is_file() for i in range(len(boxes))):
            raise ValueError("人物帧缓存不完整，请重新准备")
        if cv2.imread(str(directory / "0.jpg")) is None:
            raise ValueError("无法读取人物待机帧")
        return name, directory, boxes

    def apply_portrait(self, portrait):
        self.avatar, self.directory, self.boxes = portrait
        self.frame_count = len(self.boxes)

    def read_frame(self, index):
        frame = cv2.imread(str(self.directory / f"{index}.jpg"))
        if frame is None:
            raise ValueError(f"无法读取缓存帧 {index}")
        return frame

    def face_tensor(self, frames, indices):
        faces = []
        for frame, index in zip(frames, indices, strict=True):
            x1, y1, x2, y2 = self.boxes[index]
            faces.append(cv2.resize(frame[y1:y2, x1:x2], (self.face_size, self.face_size)))
        faces = np.stack(faces)
        masked = faces.copy()
        masked[:, self.face_size // 2:] = 0
        model_input = np.concatenate((masked, faces), axis=3).transpose(0, 3, 1, 2)
        return torch.from_numpy(model_input.astype(np.float32) / 255).to(self.device, dtype=self.dtype)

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
        audio = torch.from_numpy(windows[:, None]).to(self.device, dtype=self.dtype)
        if timing and self.face_size == 256:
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
                image = composite(frame, self.boxes[index], patch)
                jpeg = perf_counter_ns()
                images.append(encode_jpeg(image))
                self.frame_timings.write(json.dumps(dict(
                    trace, phase=start_frame, first=first, count=count, frame=first + pos, source=index,
                    blend_begin_ns=blend, jpeg_begin_ns=jpeg, ready_ns=perf_counter_ns(),
                )) + "\n")
            else:
                images.append(encode_jpeg(composite(frame, self.boxes[index], patch)))
        if timing:
            self.frame_timings.flush()
        return images
