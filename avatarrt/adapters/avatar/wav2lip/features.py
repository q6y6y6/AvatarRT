"""Incremental Wav2Lip features on the same 16 kHz sample grid as full-phrase inference."""
from time import perf_counter_ns

import numpy as np
import soxr

from ...contracts import AVATAR_FPS, MEDIA_FRAME_BYTES, RATE

MODEL_RATE = 16000
HOP = 200
HALF_FFT = 400
MEL_COLUMNS = 16


def analysis_end(frame):
    last_col = frame * 80 // AVATAR_FPS + MEL_COLUMNS - 1
    return last_col * HOP + HALF_FFT


class PhraseFeatures:
    def __init__(self, *, adaptive=False):
        self.adaptive = adaptive
        self.resampler = soxr.ResampleStream(RATE, MODEL_RATE, 1, dtype="float32")
        self.audio = np.empty(0, dtype=np.float32)
        self.origin = 0
        self.size = 0
        self.frame = 0
        self.opening_faces = None

    def push(self, pcm, final):
        self.size += len(pcm)
        source = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        samples = self.resampler.resample_chunk(source, last=final)
        self.audio = np.concatenate((self.audio, samples))
        if final:
            self.audio = np.pad(self.audio, (0, MODEL_RATE // 5))

    def next_batch(self, batch_size, final, first_batch):
        limit = (self.size + MEDIA_FRAME_BYTES - 1) // MEDIA_FRAME_BYTES
        target = first_batch if self.frame < batch_size else batch_size
        count = min(target, limit - self.frame)
        if count <= 0 or (not final and count < target):
            return None
        end = analysis_end(self.frame + count - 1)
        available = self.origin + len(self.audio)
        if final or end <= available:
            return count, end
        # A TTS chunk can end three complete windows into a steady four-frame
        # batch. Release them without padding or changing the opening batch.
        if self.adaptive and self.frame >= batch_size and count == 4:
            end = analysis_end(self.frame + 2)
            if end <= available:
                return 3, end
        return None

    def batches(self, renderer, start_frame, batch_size, final, first_batch, trace=None):
        while batch := self.next_batch(batch_size, final, first_batch):
            count, end = batch
            profile = trace is not None and self.frame < 6
            if profile:
                trace["mel_begin_ns"] = perf_counter_ns()
            first_col = self.frame * 80 // AVATAR_FPS
            # Align to the full-phrase STFT grid. Keep the left FFT half and one
            # extra hop for the pre-emphasis filter's previous sample.
            left = max(0, (first_col - 3) * HOP)
            mel = renderer.melspectrogram(self.audio[left-self.origin:end-self.origin]).astype(np.float32)
            options = {}
            if profile:
                trace["mel_ready_ns"] = perf_counter_ns()
                options["trace"] = trace
            if self.opening_faces is not None:
                options["opening_faces"] = self.opening_faces
            frames = renderer.batch(mel, start_frame, self.frame, count, mel_start=left // HOP, **options)
            if self.opening_faces is not None and (self.frame + count >= 2 or (final and (self.frame + count) * MEDIA_FRAME_BYTES >= self.size)):
                self.opening_faces = None
            del options
            yield frames
            self.frame += count
            keep = max(0, (self.frame * 80 // AVATAR_FPS - 3) * HOP)
            self.audio = self.audio[keep-self.origin:]
            self.origin = keep
