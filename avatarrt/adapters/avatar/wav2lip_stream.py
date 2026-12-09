"""Incremental Wav2Lip features on the same 16 kHz sample grid as full-phrase inference."""
import numpy as np
import soxr

from ..contracts import AVATAR_FPS, MEDIA_FRAME_BYTES, RATE

MODEL_RATE = 16000
HOP = 200
HALF_FFT = 400
MEL_COLUMNS = 16


class PhraseFeatures:
    def __init__(self):
        self.resampler = soxr.ResampleStream(RATE, MODEL_RATE, 1, dtype="float32")
        self.audio = np.empty(0, dtype=np.float32)
        self.origin = 0
        self.size = 0
        self.frame = 0

    def push(self, pcm, final):
        self.size += len(pcm)
        source = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        samples = self.resampler.resample_chunk(source, last=final)
        self.audio = np.concatenate((self.audio, samples))
        if final:
            self.audio = np.pad(self.audio, (0, MODEL_RATE // 5))

    def batches(self, renderer, start_frame, batch_size, final):
        limit = (self.size + MEDIA_FRAME_BYTES - 1) // MEDIA_FRAME_BYTES
        while self.frame < limit:
            count = min(batch_size, limit - self.frame)
            last_col = (self.frame + count - 1) * 80 // AVATAR_FPS
            end = (last_col + MEL_COLUMNS - 1) * HOP + HALF_FFT
            if not final and (count < batch_size or end > self.origin + len(self.audio)):
                break
            first_col = self.frame * 80 // AVATAR_FPS
            # Align to the full-phrase STFT grid. Keep the left FFT half and one
            # extra hop for the pre-emphasis filter's previous sample.
            left = max(0, (first_col - 3) * HOP)
            mel = renderer.melspectrogram(self.audio[left-self.origin:end-self.origin]).astype(np.float32)
            yield renderer.batch(mel, start_frame, self.frame, count, mel_start=left // HOP)
            self.frame += count
            keep = max(0, (self.frame * 80 // AVATAR_FPS - 3) * HOP)
            self.audio = self.audio[keep-self.origin:]
            self.origin = keep
