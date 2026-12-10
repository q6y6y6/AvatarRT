"""Start the CUDA MuseTalk 1.5 avatar service."""
import argparse
from pathlib import Path

from aiohttp import web

from .renderer import MuseTalk
from ..phrase_service import create_app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("models", "video", "detector-weights", "cache"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--port", type=int, default=19184)
    args = parser.parse_args()
    engine = MuseTalk(args.models, args.video, args.detector_weights, args.cache)
    web.run_app(create_app(engine), host="127.0.0.1", port=args.port, handler_cancellation=True)


if __name__ == "__main__":
    main()
