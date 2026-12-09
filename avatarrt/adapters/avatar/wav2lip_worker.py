"""A local HTTP renderer for Wav2Lip256 and the original 96-pixel Wav2Lip."""
import argparse
import asyncio
import base64
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from uuid import uuid4

import cv2
import numpy as np
import soxr
import torch
from aiohttp import web

from .wav2lip_stream import MODEL_RATE, PhraseFeatures
from ..contracts import AVATAR_FPS, MAX_AVATAR_AUDIO_BYTES, MAX_JPEG_BYTES, MEDIA_FRAME_BYTES, RATE

BATCH_SIZE = 4


def encode_jpeg(frame):
    for quality in (85, 70, 50):
        encoded, image = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not encoded:
            raise RuntimeError("无法编码人物画面")
        if image.nbytes <= MAX_JPEG_BYTES:
            return image.tobytes()
    raise ValueError("人物画面超出 JPEG 大小限制")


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
        period = max(1, 2 * (self.frame_count - 1))
        cycle = [(start_frame + pos) % period for pos in range(first, first + count)]
        return [min(index, period - index) for index in cycle]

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


def create_app(renderer, first_batch=BATCH_SIZE, *, stream_batch=BATCH_SIZE, profile=False):
    if first_batch > stream_batch:
        raise ValueError("流式首批不能大于稳态批量")
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="wav2lip")
    render_lock = asyncio.Lock()

    async def health(_request):
        return web.json_response({"ready": True, "fps": AVATAR_FPS, "source_frames": renderer.frame_count,
                                  "face_size": renderer.face_size, "device": renderer.device})

    @lru_cache(maxsize=64)
    def idle_jpeg(index):
        return (renderer.directory / f"{index}.jpg").read_bytes()

    async def idle(request):
        try:
            index = int(request.query.get("frame", "0"))
        except ValueError:
            raise web.HTTPBadRequest(text="无效的待机帧")
        if not 0 <= index < renderer.frame_count:
            raise web.HTTPNotFound()
        jpeg = await asyncio.to_thread(idle_jpeg, index)
        return web.Response(body=jpeg, content_type="image/jpeg", headers={
            "Cache-Control": "no-store", "X-Avatar-Frames": str(renderer.frame_count),
            "X-Avatar-Fps": str(AVATAR_FPS),
        })

    async def render(request):
        if request.content_type != "application/octet-stream":
            raise web.HTTPUnsupportedMediaType(text="需要 application/octet-stream")
        pcm = await request.read()
        try:
            start_frame = int(request.query.get("start_frame", "0"))
        except ValueError:
            raise web.HTTPBadRequest(text="无效的起始帧")
        if start_frame < 0 or not pcm or len(pcm) % 2:
            raise web.HTTPBadRequest(text="需要单声道 22050 Hz PCM16 和有效的起始帧")

        loop = asyncio.get_running_loop()
        count = (len(pcm) + MEDIA_FRAME_BYTES - 1) // MEDIA_FRAME_BYTES
        async with render_lock:
            mel = await loop.run_in_executor(executor, renderer.features, pcm)
            response = web.StreamResponse(headers={"Content-Type": "application/x-ndjson"})
            await response.prepare(request)
            for first in range(0, count, BATCH_SIZE):
                batch = await loop.run_in_executor(executor, renderer.batch, mel, start_frame,
                                                   first, min(BATCH_SIZE, count - first))
                for index, frame in enumerate(batch, first):
                    event = {"type": "frame", "index": index, "jpeg": base64.b64encode(frame).decode()}
                    await response.write((json.dumps(event) + "\n").encode())
            await response.write((json.dumps({"type": "done", "frames": count}) + "\n").encode())
        return response

    async def render_stream(request):
        try:
            start = int(request.query.get("start_frame", "0"))
            if start < 0:
                raise ValueError
        except ValueError:
            raise web.HTTPBadRequest(text="无效的起始帧")
        ws = web.WebSocketResponse(max_msg_size=4 * MEDIA_FRAME_BYTES + 1)
        await ws.prepare(request)
        features = PhraseFeatures()
        loop = asyncio.get_running_loop()

        trace = None
        if profile:
            trace = {"request": request.query.get("trace_id") or uuid4().hex, "phase_ns": perf_counter_ns()}

        # Start once the peer supplies the phase, while it sends the initial PCM.
        encoder_trace = {} if profile else None
        opening = (loop.run_in_executor(executor, renderer.opening_faces, start, encoder_trace)
                   if renderer.prefetch_face and first_batch <= 2 else None)

        def process(final):
            yield from features.batches(renderer, start, stream_batch, final, first_batch, trace)

        index = 0
        try:
            async for msg in ws:
                final = msg.type == web.WSMsgType.TEXT and msg.data == "end"
                if final:
                    pcm = b""
                elif msg.type == web.WSMsgType.BINARY:
                    pcm = msg.data
                else:
                    break
                if ((not final and not pcm) or len(pcm) % 2 or (final and not features.size)
                        or features.size + len(pcm) > MAX_AVATAR_AUDIO_BYTES):
                    await ws.close(code=1008, message=b"Invalid PCM")
                    return ws
                if trace is not None and index < 6:
                    trace.setdefault("first_packet_ns", perf_counter_ns())
                    trace["context_packet_ns"] = perf_counter_ns()
                features.push(pcm, final)
                if not features.next_batch(stream_batch, final, first_batch) and not final:
                    await ws.send_str("ready")
                    continue
                if trace is not None and index < 6:
                    trace["context_ready_ns"] = perf_counter_ns()
                if opening is not None:
                    features.opening_faces = await opening
                    opening = None
                    if profile:
                        trace.update(encoder_trace)
                batches = process(final)
                while True:
                    async with render_lock:
                        frames = await loop.run_in_executor(executor, next, batches, None)
                    if frames is None:
                        break
                    for frame in frames:
                        await ws.send_bytes(index.to_bytes(4, "big") + frame)
                        index += 1
                await ws.send_str("done" if final else "ready")
                if final:
                    break
        finally:
            if opening is not None:
                # A queued prefetch can be cancelled; a running batch owns only its two frames.
                if not opening.cancel() and not opening.cancelled():
                    opening.exception()
            # The request owns features. An already-running executor batch releases
            # its references when it returns; do not mutate it across threads.
        await ws.close()
        return ws

    async def close(_app):
        executor.shutdown(wait=True, cancel_futures=True)

    app = web.Application(client_max_size=MAX_AVATAR_AUDIO_BYTES + 1)
    app.router.add_get("/health", health)
    app.router.add_get("/idle.jpg", idle)
    app.router.add_post("/render", render)
    app.router.add_get("/render-stream", render_stream)
    app.on_cleanup.append(close)
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AvatarRT Wav2Lip 人物驱动")
    parser.add_argument("--original-root", type=Path, help="使用原版 96×96 模型源码及官方 SD-NOGAN 权重")
    parser.add_argument("--device", choices=("default", "cuda"), default="default")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--engine-root", type=Path, required=True)
    parser.add_argument("--detector-weights", type=Path, required=True)
    parser.add_argument("--port", type=int, default=19184)
    parser.add_argument("--prefetch-face", action="store_true", help="流式首批为 1 或 2 帧时预编码本句前两帧（Wav2Lip256）")
    parser.add_argument("--frame-timings", type=argparse.FileType("a", encoding="utf-8"),
                        help="将渲染批量与逐帧合成耗时追加到 JSONL 文件")
    parser.add_argument("--stream-batch", type=int, choices=(2, BATCH_SIZE), default=BATCH_SIZE,
                        help="流式稳态推理批量，整句接口不受影响")
    parser.add_argument("--first-batch", type=int, choices=(1, 2, BATCH_SIZE), default=BATCH_SIZE,
                        help="流式句段开头的推理批量，之后恢复常规批量")
    args = parser.parse_args()
    if args.first_batch > args.stream_batch:
        parser.error("--first-batch 不能大于 --stream-batch")
    with TemporaryDirectory(prefix="avatarrt-frames-") as directory:
        try:
            renderer = Wav2LipRenderer(args.video, args.weights, args.engine_root, args.detector_weights,
                                       Path(directory), args.original_root, args.device, args.prefetch_face,
                                       args.frame_timings)
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            parser.error(str(exc))
        web.run_app(create_app(renderer, args.first_batch, stream_batch=args.stream_batch,
                               profile=args.frame_timings is not None), host="127.0.0.1", port=args.port, handler_cancellation=True)
