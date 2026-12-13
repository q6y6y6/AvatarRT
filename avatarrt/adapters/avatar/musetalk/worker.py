"""Start the CUDA MuseTalk 1.5 avatar service."""
import argparse
from pathlib import Path

from aiohttp import web
from ..library import Library

from .renderer import MuseTalk
from ..phrase_service import create_app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("models", "video", "detector-weights", "cache"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--cuda-graph", action="store_true", help="复用四帧 Whisper 和 UNet 推理图")
    parser.add_argument("--port", type=int, default=19184)
    parser.add_argument("--library-dir", type=Path, help="人物库目录，默认位于人物原片旁的 avatar-library")
    args = parser.parse_args()
    video = args.video.resolve()
    library_dir = (args.library_dir or video.parent / "avatar-library").resolve()
    engine = MuseTalk(args.models, args.video, args.detector_weights, args.cache)
    app = create_app(engine, warmup=lambda: engine.warmup(args.cuda_graph))
    Library(library_dir, engine, "musetalk", video).install(app)
    web.run_app(app, host="127.0.0.1", port=args.port, handler_cancellation=True)


if __name__ == "__main__":
    main()
