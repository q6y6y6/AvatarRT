import wave
from io import BytesIO
import numpy as np


MODEL = "vits-icefall-zh-aishell3"


def load_model(directory):
    import sherpa_onnx as sherpa

    rules = ("phone.fst", "date.fst", "number.fst")
    for name in ("model.onnx", "tokens.txt", "lexicon.txt", *rules):
        if not (directory / name).is_file():
            raise FileNotFoundError(directory / name)
    config = sherpa.OfflineTtsConfig()
    config.model.vits.model = str(directory / "model.onnx")
    config.model.vits.tokens = str(directory / "tokens.txt")
    config.model.vits.lexicon = str(directory / "lexicon.txt")
    config.model.num_threads = 2
    config.rule_fsts = ",".join(str(directory / name) for name in rules)
    return sherpa.OfflineTts(config)


def synthesize(model, text, speaker, cancelled):
    audio = model.generate(text, sid=speaker, callback=lambda samples, progress: int(not cancelled.is_set()))
    samples = np.asarray(audio.samples)
    if not samples.size:
        raise ValueError("模型未返回语音")
    output = BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setparams((1, 2, audio.sample_rate, 0, "NONE", "not compressed"))
        wav.writeframes(np.rint(np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
    return output.getvalue()
