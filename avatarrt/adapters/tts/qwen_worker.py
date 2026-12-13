"""Compatibility entry point for qwen.worker."""
from .qwen.worker import QwenSpeech, create_app, main

__all__ = ["QwenSpeech", "create_app", "main"]


if __name__ == "__main__":
    main()
