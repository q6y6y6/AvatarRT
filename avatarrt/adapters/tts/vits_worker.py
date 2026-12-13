"""Compatibility entry point for vits.worker."""
from .vits.worker import MODEL, create_app, load_model, main, synthesize

__all__ = ["MODEL", "create_app", "load_model", "main", "synthesize"]


if __name__ == "__main__":
    main()
