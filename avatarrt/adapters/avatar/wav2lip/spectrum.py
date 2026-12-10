"""Map 16 kHz audio to the mel scale expected by both Wav2Lip checkpoints."""
from functools import cache

import librosa
import numpy as np
from scipy.signal import lfilter

from .features import HALF_FFT, HOP, MODEL_RATE


@cache
def mel_filterbank():
    return librosa.filters.mel(sr=MODEL_RATE, n_fft=2 * HALF_FFT, n_mels=80, fmin=55, fmax=7600)


def melspectrogram(samples):
    filtered = lfilter([1, -0.97], [1], samples)
    magnitude = np.abs(librosa.stft(filtered, n_fft=2 * HALF_FFT, hop_length=HOP))
    mel = mel_filterbank() @ magnitude
    decibels = 20 * np.log10(np.maximum(1e-5, mel)) - 20
    return np.clip(8 * ((decibels + 100) / 100) - 4, -4, 4)
