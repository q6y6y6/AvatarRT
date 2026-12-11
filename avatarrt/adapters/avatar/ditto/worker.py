"""Start the Ditto avatar service."""
import argparse
from pathlib import Path

from aiohttp import web
from ..library import Library

from ..phrase_service import create_app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--hubert-device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--decoder-batch", type=int, choices=(1, 5, 10), default=10)
    parser.add_argument("--library-dir", type=Path, help="人物库目录，默认位于人物原片旁的 avatar-library")
    args = parser.parse_args()
    from .renderer import Ditto

    video = args.video.resolve()
    library_dir = (args.library_dir or video.parent / "avatar-library").resolve()
    engine = Ditto(args.workspace.resolve(), video, args.hubert_device, args.decoder_batch)
    app = create_app(engine)
    Library(library_dir, engine, "ditto", video).install(app)
    web.run_app(app, host="127.0.0.1", port=args.port, handler_cancellation=True)


if __name__ == "__main__":
    main()
