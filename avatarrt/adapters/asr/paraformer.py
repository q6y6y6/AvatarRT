"""Offline Paraformer speech recognition."""
from .sherpa import SherpaRecognizer


class Paraformer(SherpaRecognizer):
    def __init__(self, directory):
        from sherpa_onnx import OfflineRecognizer

        def load(model, tokens):
            return OfflineRecognizer.from_paraformer(
                paraformer=model, tokens=tokens, num_threads=2, provider="cpu")

        super().__init__(directory, load)
