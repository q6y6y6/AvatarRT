"""Compatibility entry point for wav2lip.worker."""
from .wav2lip.worker import BATCH_SIZE, Wav2LipRenderer, create_app, main, render_device

__all__ = ["BATCH_SIZE", "Wav2LipRenderer", "create_app", "main", "render_device"]


if __name__ == "__main__":
    main()
