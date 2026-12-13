"""Verify the reference models or fetch missing public files into a deployment directory."""
import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
from http.client import HTTPException
import os
from pathlib import Path
import re
import shutil
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import urlopen

ASR = "sensevoice-small-int8"
QWEN = "Qwen3-1.7B"
SPEECH = "Qwen3-TTS-12Hz-0.6B-CustomVoice"
VITS = "vits-icefall-zh-aishell3"
VAD = "silero_vad.onnx"
WAV2LIP = "wav2lip256.pth"
S3FD = "s3fd-619a316812.pth"
FILE_COUNTS = {VAD: 1, ASR: 2, S3FD: 1, WAV2LIP: 1, VITS: 6, QWEN: 9, SPEECH: 10}
HUB = {
    ASR: ("csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17",
          "2365baeacb507f821a0c8120fcee3d484dba7a07"),
    QWEN: ("Qwen/" + QWEN, "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"),
    SPEECH: ("Qwen/" + SPEECH, "85e237c12c027371202489a0ec509ded67b5e4b5"),
}
SHERPA = "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
ARCHIVE_SHA256 = "ab468db3a3308cdd861495e0db2f25d79418a0c00639f74944c7cdf5dd8c6ec1"
DIRECT = {
    VAD: (SHERPA + "asr-models/" + VAD, 643854),
    S3FD: ("https://www.adrianbulat.com/downloads/python-fan/s3fd-619a316812.pth", 89843225),
    VITS: (SHERPA + "tts-models/" + VITS + ".tar.bz2", 31559701),
}


def manifest(tts):
    groups = {VAD, ASR}
    if tts:
        groups.update((QWEN, SPEECH if tts == "qwen" else VITS, S3FD, WAV2LIP))
    files = {}
    counts = Counter()
    for line in Path(__file__).with_name("models.sha256").read_text().splitlines():
        fields = line.split()
        if len(fields) != 2 or not re.fullmatch("[0-9a-f]{64}", fields[0]):
            raise ValueError("参考模型清单格式错误")
        digest, name = fields
        path = Path(name)
        if (not path.parts or path.is_absolute() or ".." in path.parts or str(path) != name
                or name in files):
            raise ValueError("模型清单中的路径无效或重复")
        counts[path.parts[0]] += 1
        files[name] = digest
    if counts != FILE_COUNTS:
        raise ValueError("参考模型清单不完整或版本不匹配")
    return {k: v for k, v in files.items() if k.partition("/")[0] in groups}


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def unpack_vits(archive, work):
    # Never extract paths, links or metadata from the archive itself.
    expected = {name for name in manifest("vits") if name.startswith(VITS + "/")}
    (work / VITS).mkdir()
    with tarfile.open(archive, "r|bz2") as bundle:
        for item in bundle:
            if item.name not in expected:
                continue
            if not item.isfile():
                raise ValueError("模型压缩包包含异常条目")
            with bundle.extractfile(item) as source, (work / item.name).open("xb") as target:
                shutil.copyfileobj(source, target)
            expected.remove(item.name)
    if expected:
        raise ValueError("模型压缩包缺少必需文件")


def fetch(name, work):
    group, _, filename = name.partition("/")
    if group in HUB:
        from huggingface_hub import hf_hub_download

        repo, revision = HUB[group]
        try:
            source = hf_hub_download(repo, filename, revision=revision, token=False, local_dir=work / group)
        except Exception as exc:
            # Hub/HTTP exceptions may contain signed download URLs.
            raise OSError(f"Hugging Face 下载失败（{type(exc).__name__}）") from exc
        return Path(source)
    if group == VITS and (work / name).is_file():
        return work / name

    url, size = DIRECT[group]
    path = work / (group + ".tar.bz2" if group == VITS else group)
    with urlopen(url, timeout=60) as response, path.open("xb") as target:
        while block := response.read(1 << 20):
            if target.tell() + len(block) > size:
                raise ValueError("下载大小超过参考版本")
            target.write(block)
    if group == VITS:
        if sha256(path) != ARCHIVE_SHA256:
            raise ValueError("VITS 压缩包校验失败")
        unpack_vits(path, work)
    return work / name


def publish(source, destination):
    # Check each directory again after the download. A directory replaced with a
    # symlink must not redirect a write into an operator's existing model tree.
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    with ExitStack() as stack:
        parent = os.open(destination.anchor, flags)
        stack.callback(os.close, parent)
        for name in destination.parent.parts[1:]:
            try:
                child = os.open(name, flags, dir_fd=parent)
            except FileNotFoundError:
                os.mkdir(name, dir_fd=parent)
                child = os.open(name, flags, dir_fd=parent)
            stack.callback(os.close, child)
            parent = child
        os.link(source, destination.name, dst_dir_fd=parent)


def prepare(root, expected, download):
    problems = 0
    for name, digest in expected.items():
        path = root / name
        if path.is_file():
            if sha256(path) == digest:
                print("已校验", name)
                continue
            reason = "与参考版本不符，保留原文件"
        elif path.exists() or path.is_symlink():
            reason = "目标路径已占用"
        elif name == WAV2LIP:
            reason = "请按 docs/models.md 核对许可并手动准备"
        elif download is None:
            reason = "缺少文件"
        elif any(parent.is_symlink() for parent in path.parents if parent.is_relative_to(root)):
            reason = "跳过符号链接目录"
        else:
            print("正在下载", name, flush=True)
            source = fetch(name, download)
            if sha256(source) != digest:
                raise ValueError(f"{name} 校验失败，未安装")
            publish(source, path)
            print("已安装", name)
            continue
        print(f"{name} — {reason}")
        problems += 1
    return int(problems > 0)


def main(argv=None):
    parser = argparse.ArgumentParser(description="检查参考模型，或仅下载缺少的公开文件。不会替换已有权重。")
    parser.add_argument("action", choices=("check", "fetch"), help="check 离线校验，fetch 允许联网下载")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--tts", choices=("qwen", "vits"), default="qwen")
    group.add_argument("--gateway-only", action="store_true", help="仅准备 SenseVoice 和 Silero")
    parser.add_argument("--models-dir", type=Path, default=Path(__file__).resolve().parents[2] / "models")
    args = parser.parse_args(argv)
    root = Path(os.path.abspath(args.models_dir))
    try:
        files = manifest(None if args.gateway_only else args.tts)
        if args.action == "check":
            return prepare(root, files, None)
        if root.is_symlink() or any(path.is_symlink() for path in root.parents):
            raise ValueError("模型目录是符号链接，请用 --models-dir 明确指定写入位置")
        root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=root) as temp:
            return prepare(root, files, Path(temp))
    except ModuleNotFoundError:
        print("请在安装了 huggingface_hub 的主环境中运行 fetch")
    except ValueError as exc:
        print(f"模型准备失败，{exc}")
    except (OSError, HTTPException, tarfile.TarError) as exc:
        error = type(exc.__cause__ or exc).__name__
        print(f"模型准备失败（{error}），请核对来源、网络、目录权限和磁盘空间")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
