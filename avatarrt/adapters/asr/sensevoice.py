"""Offline SenseVoice speech recognition."""
from .sherpa import SherpaRecognizer


class SenseVoice(SherpaRecognizer):
    supports_early_asr = True

    def __init__(self, directory):
        from sherpa_onnx import OfflineRecognizer

        def load(model, tokens):
            return OfflineRecognizer.from_sense_voice(
                model=model, tokens=tokens, language="zh", use_itn=True, num_threads=2, provider="cpu")

        super().__init__(directory, load)
