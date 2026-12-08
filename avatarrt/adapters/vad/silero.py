"""Build a Silero speech activity detector."""

SAMPLE_RATE = 16000
END_SILENCE_SECONDS = 0.55
VAD_WINDOW_SIZE = 512


def create_silero_detector(vad_path):
    import sherpa_onnx

    config = sherpa_onnx.VadModelConfig()
    config.sample_rate = SAMPLE_RATE
    config.silero_vad.model = str(vad_path)
    config.silero_vad.window_size = VAD_WINDOW_SIZE
    config.silero_vad.min_silence_duration = END_SILENCE_SECONDS
    config.silero_vad.min_speech_duration = 0.2
    config.silero_vad.max_speech_duration = 30
    return sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=35)
