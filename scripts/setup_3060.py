"""Install the two isolated Python environments for the Linux RTX 3060 deployment."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
TORCH = ("torch==2.9.1+cu126", "torchvision==0.24.1+cu126", "torchaudio==2.9.1+cu126")
CUDA_INDEX = "https://download.pytorch.org/whl/cu126"
MARKER = ".avatarrt-setup"


def main(argv=None):
    parser = argparse.ArgumentParser(description="为 Linux RTX 3060 单独创建 Python 3.12 环境")
    parser.add_argument("--plan", action="store_true", help="只打印计划，不安装")
    parser.add_argument("--tts", choices=("qwen", "vits"), default="qwen")
    parser.add_argument("--vp8", action="store_true", help="安装网关可选的 VP8 编码依赖")
    parser.add_argument("--wheelhouse", type=Path, help="仅从给定的本机目录安装 Python 包")
    parser.add_argument("--fetch-models", action="store_true", help="安装后联网补齐可自动下载的参考模型")
    args = parser.parse_args(argv)
    if sys.version_info[:2] != (3, 12) and not args.plan:
        print("请使用 python3.12 运行此安装脚本")
        return 2
    offline = []
    if args.wheelhouse:
        if not args.wheelhouse.is_dir():
            print("找不到本机安装包目录", args.wheelhouse)
            return 2
        offline = ["--no-index", "--find-links", args.wheelhouse.resolve()]

    env = {key: value for key, value in os.environ.items() if not key.startswith("PIP_")}
    env["PIP_CONFIG_FILE"] = os.devnull

    def run(*command):
        print(shlex.join(map(str, command)), flush=True)
        if not args.plan:
            subprocess.run(command, check=True, env=env)

    root = REPO.parent
    main_env = root / "env"
    targets = [main_env]
    if args.tts == "qwen":
        targets.append(root / "tts-env")

    def available(target):
        if args.plan:
            return True
        marker = target / MARKER
        if (target.is_symlink() or marker.is_symlink() or (target / "pyvenv.cfg").is_symlink()
                or (target.exists() and not marker.is_file())):
            print(f"保留已有环境 {target}。已有部署可直接运行 doctor，首次安装请使用空工作目录。")
            return False
        return True

    if not all(map(available, targets)):
        return 1

    try:
        for target in targets:
            # The previous environment may have taken several minutes to install.
            if not available(target):
                return 1
            if not args.plan and not target.exists():
                target.mkdir()
                (target / MARKER).touch(exist_ok=False)
            run(sys.executable, "-Im", "venv", target)
            py = target / "bin/python"
            pip = [py, "-Im", "pip", "--isolated", "--require-virtualenv"]
            install = [*pip, "install", *offline]
            if not offline:
                run(*install, "--upgrade", "pip")
            run(*install, *TORCH, *([] if offline else ["--index-url", CUDA_INDEX]))
            if target == main_env:
                optional = ["av>=17,<18"] if args.vp8 else []
                run(*install, "-r", REPO / "requirements.txt", "transformers==5.22.2", "accelerate",
                    "librosa==0.10.2.post1", "opencv-python-headless==4.10.0.84", "tqdm", *optional)
                run(py, "-Ic", "import cv2, librosa, scipy, torch, transformers, sherpa_onnx")
            else:
                run(*install, "faster-qwen3-tts==0.2.6", "qwen-tts==0.1.1", "aiohttp>=3.11,<4")
                run(py, "-Ic", "from qwen_tts import Qwen3TTSModel; from faster_qwen3_tts import FasterQwen3TTS")
            run(*pip, "check")
        if args.fetch_models:
            run(main_env / "bin/python", "-I", REPO / "scripts/prepare_models.py", "fetch", "--tts", args.tts)
    except (subprocess.CalledProcessError, OSError) as exc:
        print(f"上一步未完成（{type(exc).__name__}）。检查上方信息，修复后可重复执行。")
        return 1

    if not args.plan:
        print("Python 环境已就绪。按 docs/models.md 准备模型与初始视频，再执行预检。")
        if args.tts == "vits":
            print("export AVATARRT_TTS_BACKEND=vits")
        if args.vp8:
            print("export AVATARRT_VIDEO_CODEC=vp8")
        print(shlex.join([str(REPO / "scripts/rtx3060"), "doctor"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
