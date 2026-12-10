"""Start the Ditto avatar service."""
import argparse
from pathlib import Path

from aiohttp import web

from .renderer import Ditto
from ..phrase_service import create_app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--hubert-device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    app = create_app(Ditto(args.workspace.resolve(), args.video.resolve(), args.hubert_device))
    web.run_app(app, host="127.0.0.1", port=args.port, handler_cancellation=True)


if __name__ == "__main__":
    main()
