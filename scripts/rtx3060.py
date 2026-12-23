"""检查和管理本机的 AvatarRT 用户级 systemd 服务。"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
from uuid import uuid4

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO.parent
PORTRAIT = ROOT / "assets/portrait.mp4"
sys.path.insert(0, str(REPO))
from avatarrt.settings import max_sessions, prompt_text, public_origin  # noqa: E402 - isolated checkout above

LLM = "Qwen3-1.7B"
QWEN_TTS = "Qwen3-TTS-12Hz-0.6B-CustomVoice"
INDEX_TTS = "IndexTTS-2.5"
INDEX_VOICE = "SSB0005_v1"
VITS = "vits-icefall-zh-aishell3"
DEFAULTS = {
    "INSTANCE": "", "BASE_PORT": "19380", "SHARE_GPU": "0", "MAX_SESSIONS": "1",
    "PUBLIC_ORIGIN": None, "SYSTEM_PROMPT_FILE": None, "LIBRARY": "1",
    "TTS_BACKEND": "qwen", "TTS_VOICE": "Serena", "TTS_SPEAKERS": None, "TTS_FORMAT": "pcm",
    "AVATAR_BACKEND": "wav2lip", "AVATAR_INPUT": "stream", "VIDEO_CODEC": "jpeg",
    "LIVETALKING_AVATAR": "morph_sfhq01f",
    "DITTO_DECODER_BATCH": "10", "PLAYBACK_PROFILE": None, "LATENCY_TRIAL": None,
}


def settings(path):
    values = {}
    if path:
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            key, sep, value = line.partition("=")
            name = key.removeprefix("AVATARRT_")
            if name == "AVATAR_PYTHON":
                raise ValueError(f"{path}:{n} 解释器只能通过环境变量 AVATARRT_AVATAR_PYTHON 指定")
            if not sep or name == key or name not in DEFAULTS or name in values:
                raise ValueError(f"{path}:{n} 未知或重复的配置项，需要 AVATARRT_名称=值")
            values[name] = value.strip()
    defaults = DEFAULTS
    backend = os.environ.get("AVATARRT_TTS_BACKEND", values.get("TTS_BACKEND"))
    if backend == "indextts":
        defaults = DEFAULTS | {"TTS_VOICE": INDEX_VOICE, "TTS_FORMAT": "wav", "TTS_SPEAKERS": ""}
    elif backend == "vits":
        defaults = DEFAULTS | {"TTS_VOICE": "66", "TTS_FORMAT": "wav", "TTS_SPEAKERS": ""}
    config = {k: os.environ.get("AVATARRT_" + k, values.get(k, v)) for k, v in defaults.items()}
    # The original Bash launcher treated empty legacy overrides as unset.
    for key in ("AVATAR_INPUT", "AVATAR_BACKEND", "TTS_FORMAT", "DITTO_DECODER_BATCH",
                "PLAYBACK_PROFILE", "LATENCY_TRIAL"):
        if config[key] == "":
            config[key] = defaults[key]
    return config


def choice(cfg, key, *choices):
    if cfg[key] not in choices:
        raise ValueError(f"AVATARRT_{key} 可选值为 {', '.join(choices)}")
    return cfg[key]


def plan(cfg, ports, work, speakers):
    """Build worker commands and checks together so unselected models stay optional."""
    avatar_input = choice(cfg, "AVATAR_INPUT", "stream", "pipeline", "phrase")
    backend = choice(cfg, "TTS_BACKEND", "qwen", "vits", "indextts")
    tts_format = choice(cfg, "TTS_FORMAT", "wav") if backend != "qwen" else choice(cfg, "TTS_FORMAT", "pcm", "wav")
    voice = cfg["TTS_VOICE"]
    if not re.fullmatch(r"[a-zA-Z0-9_]+", voice):
        raise ValueError("AVATARRT_TTS_VOICE 需要有效的预设音色名称或编号")
    try:
        limit = max_sessions(cfg["MAX_SESSIONS"])
    except ValueError as exc:
        raise ValueError("AVATARRT_MAX_SESSIONS 须为 1 至 32 的整数") from exc
    if cfg["PLAYBACK_PROFILE"] is not None:
        profile = choice(cfg, "PLAYBACK_PROFILE", "realtime", "stable", "compatible")
    elif cfg["LATENCY_TRIAL"] is not None:
        profile = "stable" if choice(cfg, "LATENCY_TRIAL", "0", "1") == "1" else "compatible"
    else:
        profile = "realtime" if cfg["AVATAR_BACKEND"] == "wav2lip" else "stable"

    py = ROOT / "env/bin/python"
    models = ROOT / "models"
    asr, vad = models / "sensevoice-small-int8", models / "silero_vad.onnx"
    avatar, avatar_packages, required = avatar_plan(cfg, work, profile)
    required += [asr / "model.int8.onnx", asr / "tokens.txt", vad,
                models / LLM / "tokenizer.json", models / LLM / "tokenizer_config.json"]
    packages = [([py], "aiohttp numpy soxr torch transformers accelerate safetensors sherpa_onnx"),
                avatar_packages]
    if backend == "indextts":
        tts = INDEX_TTS
        lab = ROOT / "indextts-lab"
        speech = ["/usr/bin/env", f"PYTHONPATH={ROOT}/indextts-http", ROOT / "indextts-env/bin/python"]
        packages.append((speech, "aiohttp numpy torch torchaudio transformers peft omegaconf safetensors"))
        required.extend(lab / name for name in (
            "runtime/indextts/infer_v2_5.py", "fixed_v1/lora_model.py", "fixed_v1/text_alignment.py",
            "runtime/checkpoints/config.yaml", "runtime/checkpoints/gpt.pth",
            "runtime/checkpoints/s2mel.pth", "runtime/checkpoints/codec.pth",
            "data/aishell3_SSB0005/train/wav/SSB0005/SSB00050010.wav",
            "results/SSB0005_lora_run001/checkpoints/epoch_008/adapter/adapter_config.json",
            "results/SSB0005_lora_run001/checkpoints/epoch_008/adapter/adapter_model.safetensors"))
    elif backend == "vits":
        speech, tts = [py], VITS
        required.extend(models / tts / name for name in (
            "model.onnx", "tokens.txt", "lexicon.txt", "phone.fst", "date.fst", "number.fst"))
    else:
        tts = QWEN_TTS
        tts_env = ROOT / "tts-env"
        if tts_env.exists() or tts_env.is_symlink():
            speech = [tts_env / "bin/python"]
        else:
            speech = ["/usr/bin/env", f"PYTHONPATH={ROOT}/tts-packages", py]
        packages.append((speech, "aiohttp numpy torch transformers accelerate qwen_tts faster_qwen3_tts"))
        required.extend(models / tts / name for name in (
            "vocab.json", "merges.txt", "tokenizer_config.json", "preprocessor_config.json",
            "speech_tokenizer/preprocessor_config.json"))
    web = [py, "-m", "avatarrt", "--max-sessions", limit,
           "--llm-url", f"http://127.0.0.1:{ports['dialogue']}/v1/chat/completions", "--llm-model", LLM,
           "--tts-url", f"http://127.0.0.1:{ports['speech']}/v1/audio/speech", "--tts-model", tts,
           "--tts-voice", voice, "--tts-format", tts_format, "--avatar-input", avatar_input,
           "--avatar-url", f"http://127.0.0.1:{ports['avatar']}", "--asr-model-dir", asr, "--vad-model", vad]
    if choice(cfg, "VIDEO_CODEC", "jpeg", "vp8") == "vp8":
        packages.append(([py], "av"))
        web.extend(["--video-codec", "vp8"])
    if cfg["AVATAR_BACKEND"] == "livetalking":
        web.append("--avatar-emotions")
    if choice(cfg, "LIBRARY", "0", "1") == "0" or cfg["AVATAR_BACKEND"] == "livetalking":
        web.append("--no-library")
    if cfg["SYSTEM_PROMPT_FILE"] is not None:
        path = ROOT / cfg["SYSTEM_PROMPT_FILE"]
        try:
            prompt_text(path)
        except (OSError, ValueError) as exc:
            raise ValueError("AVATARRT_SYSTEM_PROMPT_FILE 需要可读的 UTF-8 角色文件（1 至 4096 字符）") from exc
        web.extend(["--system-prompt-file", path])
    if cfg["PUBLIC_ORIGIN"] is not None:
        try:
            web.extend(["--public-origin", public_origin(cfg["PUBLIC_ORIGIN"])])
        except ValueError as exc:
            raise ValueError("AVATARRT_PUBLIC_ORIGIN 需要协议、主机名和可选端口") from exc
    if profile != "compatible":
        # A LiveTalking batch delivers 400 ms in a burst. Wait for part of the
        # second batch to absorb jitter and phrase boundaries.
        buffered = cfg["AVATAR_BACKEND"] == "livetalking"
        web.extend(["--early-clause", "--buffer-ms", "480" if buffered else "160", "--vad-onset-ms", "150"])
    if profile == "realtime":
        if limit == 1:
            web.append("--early-asr")
        if tts_format == "pcm":
            web.append("--trim-opening")

    commands = {
        "dialogue": [py, "-m", "avatarrt.adapters.dialogue.qwen_worker", "--model-dir", models / LLM],
        "speech": [*speech, "-m", f"avatarrt.adapters.tts.{backend}.worker",
                   "--model-dir", lab if backend == "indextts" else models / tts, "--voice", voice],
        "avatar": avatar, "web": web,
    }
    if profile == "realtime":
        commands["dialogue"].append("--cuda-graph")
    if speakers:
        commands["web"].extend(["--tts-speakers", *speakers])
        commands["speech"].extend(["--speakers", *speakers])
    for role, command in commands.items():
        commands[role] = [*map(str, command), "--port", str(ports[role])]
    return commands, packages, required


def avatar_plan(cfg, work, profile):
    backend = choice(cfg, "AVATAR_BACKEND", "wav2lip", "musetalk", "ditto", "livetalking")
    models = ROOT / "models"
    required = []
    py_avatar = ROOT / "env/bin/python"
    if backend != "wav2lip":
        py_avatar = Path(os.environ.get("AVATARRT_AVATAR_PYTHON") or ROOT / f"{backend}-env/bin/python")
        if not py_avatar.is_absolute():
            raise ValueError("AVATARRT_AVATAR_PYTHON 需要解释器的绝对路径")
    avatar = [py_avatar, "-m", f"avatarrt.adapters.avatar.{backend}.worker"]
    if backend == "livetalking":
        name = cfg["LIVETALKING_AVATAR"]
        if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_-]{0,95}", name):
            raise ValueError("AVATARRT_LIVETALKING_AVATAR 需要有效的人物目录名")
        avatar.extend(["--workspace", ROOT, "--avatar-id", name])
        source = ROOT / "livetalking"
        artifact = source / "data/avatars" / name
        weights = ROOT / "ditto-weights"
        required.extend(source / path for path in ("avatars/ditto_avatar.py", "avatars/ditto/look.py",
                                                   "avatars/ditto/engines.py", "avatars/ditto/session.py",
                                                   "avatars/ditto/tags.py", "avatars/ditto/xemo.py",
                                                   "avatars/audio_features/pcm.py", "registry.py", "utils/logger.py"))
        required.extend(artifact / path for path in ("ditto.json", "M_c2o.pkl", "full_imgs/00000000.png",
                                                     "f_s/00000000.npy", "x_s_info/00000000.npz"))
        required.append(ROOT / "ditto-probe/core/atomic_components/cfg.py")
        required.extend(weights / path for path in ("ditto_cfg/v0.4_hubert_cfg_pytorch.pkl",
                                                    "ditto_pytorch/aux_models/hubert_streaming_fix_kv.onnx",
                                                    "ditto_pytorch/models/stitch_network.pth",
                                                    "lmdm_v0.4_hubert_fp16_trt10.engine",
                                                    "warp_b5_engines/decoder_b5_fp16.engine"))
        required.extend(weights / f"warp_hybrid_engines/hyb_seg{s}.engine" for s in "ABC")
        packages = "aiohttp cv2 numpy soxr torch onnxruntime tensorrt cuda resampy soundfile av"
        return avatar, ([py_avatar], packages), required

    required.append(PORTRAIT)
    avatar.extend(["--video", PORTRAIT, "--library-dir", work / "data/portrait-library"])
    if backend != "ditto":
        detector = models / "s3fd-619a316812.pth"
        required.append(detector)
        avatar.extend(["--detector-weights", detector])
    if backend == "wav2lip":
        weights = models / "wav2lip256.pth"
        required.append(weights)
        extras = "librosa"
        avatar.extend(["--device", "cuda", "--weights", weights])
        if profile == "realtime":
            avatar.extend(["--precision", "fp16", "--first-batch", "4", "--adaptive-batch"])
        elif profile == "stable":
            avatar.extend(["--first-batch", "2"])
    elif backend == "musetalk":
        base = ROOT / "musetalk-models"
        extras = "diffusers transformers accelerate"
        if profile == "realtime":
            avatar.append("--cuda-graph")
        avatar.extend(["--models", base, "--cache", work / "cache/musetalk"])
        required.extend(base / name for name in (
            "musetalkV15/unet.pth", "musetalkV15/musetalk.json", "sd-vae/config.json",
            "whisper/config.json", "whisper/preprocessor_config.json"))
        for stem, fallback in (("sd-vae/diffusion_pytorch_model", "sd-vae/diffusion_pytorch_model.bin"),
                               ("whisper/model", "whisper/pytorch_model.bin")):
            safe = base / f"{stem}.safetensors"
            required.append(safe if safe.is_file() else base / fallback)
    else:
        batch = choice(cfg, "DITTO_DECODER_BATCH", "1", "5", "10")
        extras = "onnxruntime tensorrt cuda mediapipe skimage filetype imageio einops"
        # Ditto derives both its weights and its writable cache from --workspace.
        avatar.extend(["--workspace", work, "--decoder-batch", batch])
        base = ROOT / "ditto-weights"
        link = work / "ditto-weights"
        if os.path.lexists(link) and link.resolve() != base.resolve():
            raise ValueError(f"{link} 已存在且指向其他权重目录，请更换实例名")
        required.extend([base / "ditto_cfg/v0.4_hubert_cfg_pytorch.pkl",
                         base / f"warp_b{batch}_engines/decoder_b{batch}_fp16.engine"])
        required.extend(base / f"warp_hybrid_engines/hyb_seg{s}.engine" for s in "ABC")
        required.extend(base / "ditto_pytorch/aux_models" / name for name in (
            "2d106det.onnx", "det_10g.onnx", "face_landmarker.task", "hubert_streaming_fix_kv.onnx", "landmark203.onnx"))
        required.extend(base / f"ditto_pytorch/models/{name}.pth" for name in (
            "appearance_extractor", "motion_extractor", "stitch_network"))
        motion = base / "lmdm_v0.4_hubert_fp16_trt10.engine"
        required.append(motion if motion.is_file() else base / "ditto_pytorch/models/lmdm_v0.4_hubert.pth")
    return avatar, ([py_avatar], f"aiohttp cv2 numpy scipy soxr torch {extras}"), required


def speaker_choices(cfg):
    if cfg["TTS_BACKEND"] == "indextts":
        if cfg["TTS_VOICE"] != INDEX_VOICE or cfg["TTS_SPEAKERS"]:
            raise ValueError(f"IndexTTS 仅支持 {INDEX_VOICE}，请留空 AVATARRT_TTS_SPEAKERS")
        return []
    if cfg["TTS_BACKEND"] == "vits":
        numbers = {str(i) for i in range(174)}
        default = cfg["TTS_VOICE"]
        if default not in numbers:
            raise ValueError("AVATARRT_TTS_VOICE 需要 0 至 173 的 AISHELL-3 音色编号")
        extra = cfg["TTS_SPEAKERS"]
        names = [v.strip() for v in extra.split(",")] if extra else []
        if any(v not in numbers for v in names):
            raise ValueError("AVATARRT_TTS_SPEAKERS 需要逗号分隔的 0 至 173 音色编号")
        return list(dict.fromkeys(v for v in names if v != default))

    config = ROOT / "models" / QWEN_TTS / "config.json"
    try:
        presets = json.loads(config.read_text())["talker_config"]["spk_id"]
        if not isinstance(presets, dict) or not presets:
            raise ValueError("预设音色表缺失或为空")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"{config} 无法读取音色配置：{exc}") from exc
    default = cfg["TTS_VOICE"].lower()
    if default not in presets:
        raise ValueError(f"AVATARRT_TTS_VOICE={cfg['TTS_VOICE']} 未收录，可选 {', '.join(presets)}")
    requested = cfg["TTS_SPEAKERS"]
    if requested is None:
        # The worker speaks Chinese. Cross-language presets remain available by explicit choice.
        chinese = ("Serena", "Vivian", "Uncle_Fu", "Dylan", "Eric")
        names = [name for name in chinese if name.lower() in presets]
    else:
        names = [part.strip() for part in requested.split(",")] if requested else []
    other = {}
    for name in names:
        if not re.fullmatch(r"[a-zA-Z0-9_]+", name) or name.lower() not in presets:
            raise ValueError(f"AVATARRT_TTS_SPEAKERS 音色无效，可选 {', '.join(presets)}")
        if name.lower() != default:
            other.setdefault(name.lower(), name)
    return list(other.values())


def model_errors(required, backend):
    files = list(required)
    directories = [ROOT / "models" / LLM]
    if backend == "qwen":
        directories.extend([ROOT / "models" / QWEN_TTS, ROOT / "models" / QWEN_TTS / "speech_tokenizer"])
    for directory in directories:
        if directory.name != QWEN_TTS:  # speaker_choices already parses the TTS model config.
            config = directory / "config.json"
            try:
                if not isinstance(json.loads(config.read_text()), dict):
                    raise ValueError("配置需要 JSON 对象")
            except (OSError, ValueError) as exc:
                yield f"{config} 无法读取模型配置：{exc}"
        single = directory / "model.safetensors"
        if single.is_file():
            files.append(single)
            continue
        index = directory / "model.safetensors.index.json"
        try:
            shards = set(json.loads(index.read_text())["weight_map"].values())
            if not shards or any(Path(s).name != s for s in shards):
                raise ValueError("无效分片文件名")
            files.extend(directory / name for name in sorted(shards))
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            yield f"{directory} 缺少单文件权重或分片索引无效：{exc}"
    for path in files:
        try:
            if not path.is_file() or not path.stat().st_size:
                yield f"缺失或空文件：{path}"
                continue
            with path.open("rb") as fh:
                if fh.read(64).startswith(b"version https://git-lfs.github.com/spec/"):
                    yield f"请下载实际文件（当前为 Git LFS 指针）：{path}"
        except OSError as exc:
            yield f"无法读取 {path}：{exc}"


def run(*args, **kwargs):
    proc = subprocess.run(args, capture_output=True, text=True, **kwargs)
    if proc.returncode:
        raise RuntimeError(f"{args[0]} 失败：{proc.stderr.strip() or proc.returncode}")
    return proc.stdout.strip()


def package_errors(packages):
    probe = """
from importlib.util import find_spec
import sys

missing = [name for name in sys.argv[1:] if not find_spec(name)]
if missing:
    print("缺少模块：", *missing)
elif sys.argv[1:] == ["av"]:
    try:
        from avatarrt.vp8 import check_vp8
        check_vp8()
    except (ImportError, ValueError) as exc:
        print(exc)
"""
    for command, names in packages:
        try:
            error = run(*command, "-Bs", "-c", probe, *names.split(), cwd=REPO,
                        env={**os.environ, "PYTHONPATH": "", "CUDA_VISIBLE_DEVICES": ""})
            if error:
                yield f"{' '.join(map(str, command))} {error}"
        except (OSError, RuntimeError) as exc:
            yield str(exc)


def portrait_errors(python):
    # Use the workers' one-frame preview, not the full upload validation pass.
    probe = """
import sys
sys.path.insert(0, sys.argv[1])
from avatarrt.adapters.avatar.library import preview

try:
    preview(sys.argv[2])
except ValueError as exc:
    print(exc)
"""
    try:
        if not PORTRAIT.is_file() or not Path(python).is_file():
            return  # Already reported by the file and dependency checks.
        error = run(python, "-IB", "-c", probe, REPO, PORTRAIT, timeout=8,
                    env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OPENCV_OPENCL_RUNTIME": "disabled",
                         "OPENBLAS_NUM_THREADS": "1"})
    except subprocess.TimeoutExpired:
        error = "读取首帧超时，请检查视频和磁盘"
    except (OSError, RuntimeError):
        error = "无法检查首帧，请检查人物环境中的 OpenCV 和视频编码"
    if error:
        yield f"初始人物视频 {PORTRAIT}：{error}"


class Deployment:
    def __init__(self, cfg):
        self.cfg = cfg
        self.smi = shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"
        name = cfg["INSTANCE"]
        if name and not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,31}", name):
            raise ValueError("AVATARRT_INSTANCE 限 1–32 位小写字母、数字或连字符，首位不能是连字符")
        self.prefix = "avatarrt-3060" + (f"-{name}" if name else "")
        self.work = ROOT / "instances" / name if name else ROOT
        port = cfg["BASE_PORT"]
        if not re.fullmatch(r"[0-9]{1,5}", port) or not 1 <= int(port) <= 65532:
            raise ValueError("AVATARRT_BASE_PORT 需要 1–65532 的起始端口，连续使用四个端口")
        base = int(port)
        self.ports = dict(dialogue=base + 1, speech=base + 2, avatar=base + 3, web=base)

    def unit(self, role):
        return f"{self.prefix}-{role}.service"

    def info(self, role):
        unit = self.unit(role)
        output = run("systemctl", "--user", "show", unit,
                     "--property=LoadState,WorkingDirectory,ActiveState,Description,MainPID")
        info = dict(line.split("=", 1) for line in output.splitlines())
        if info["LoadState"] == "not-found":
            return None
        description = rf"AvatarRT {role} [0-9a-f-]{{36}}(?: [0-9a-f]{{16}})?"
        if info.get("WorkingDirectory") != str(REPO) or not re.fullmatch(description, info["Description"]):
            raise RuntimeError(f"{unit} 不属于本工作区，未接管。请选择其他 AVATARRT_INSTANCE 和 AVATARRT_BASE_PORT")
        return info

    def listeners(self, role):
        return run("ss", "-Hlntp", f"sport = :{self.ports[role]}")

    def health(self, role, info):
        pid = info["MainPID"]
        address = f"127.0.0.1:{self.ports[role]}"
        if pid == "0" or not any(address in line.split() and f"pid={pid}," in line
                                 for line in self.listeners(role).splitlines()):
            return None
        endpoint = "ready" if role == "web" else "health"
        try:
            body = run("curl", "-qfsS", "--noproxy", "*", "--max-time", "3", "--max-filesize", "65536",
                       f"http://127.0.0.1:{self.ports[role]}/{endpoint}")
            data = json.loads(body)
        except (RuntimeError, ValueError):
            return None
        if isinstance(data, dict) and data.get("ready", True) is True:
            return data

    def status(self):
        for role in self.ports:
            info = self.info(role)
            state = info["ActiveState"] if info else "inactive"
            if state == "active":
                state = "ready" if self.health(role, info) is not None else "not-ready"
            print(f"{role:<9} {state}")

    def check_gpu(self):
        if self.cfg["SHARE_GPU"] == "1":
            return
        pids = run(self.smi, "--query-compute-apps=pid", "--format=csv,noheader,nounits")
        if pids:
            owned = {unit["MainPID"] for role in self.ports if (unit := self.info(role))}
            if set(pids.split()) - owned:
                raise RuntimeError("GPU 正被其他进程使用，未更改这些进程。请等待空闲或确认显存足够后显式设置 AVATARRT_SHARE_GPU=1")

    @staticmethod
    def signature(command):
        return hashlib.sha256(json.dumps(command).encode()).hexdigest()[:16]

    def verify(self, role, data):
        if role == "avatar":
            backend = data.get("backend") or ("wav2lip" if data.get("face_size") else data.get("model"))
            if backend != self.cfg["AVATAR_BACKEND"]:
                raise RuntimeError(f"实际人物后端为 {backend}，请先 stop 再切换后端")
            if backend == "ditto" and str(data.get("decoder_batch", 10)) != self.cfg["DITTO_DECODER_BATCH"]:
                raise RuntimeError("Ditto 解码批量不一致，请先 stop 再切换")
        if role == "speech" and data.get("voice") != self.cfg["TTS_VOICE"]:
            raise RuntimeError("合成服务的音色不一致，请先 stop 再切换")

    def check_role(self, role, command):
        info = self.info(role)
        if not info:
            if self.listeners(role):
                raise RuntimeError(f"端口 {self.ports[role]} 被占用，请设置 AVATARRT_BASE_PORT")
            return False
        data = self.health(role, info) if info["ActiveState"] == "active" else None
        if data is None:
            raise RuntimeError(f"{self.unit(role)} 未就绪，请核对端口或查看 {self.work}/logs/{role}.log")
        self.verify(role, data)
        if not info["Description"].endswith(" " + self.signature(command)):
            raise RuntimeError(f"{role} 的启动参数已改变或仍运行旧版，请先 stop 再启动")
        return True

    def preflight(self):
        choice(self.cfg, "SHARE_GPU", "0", "1")
        errors = []
        try:
            speakers = speaker_choices(self.cfg)
        except ValueError as exc:
            errors.append(str(exc))
            speakers = []
        commands, packages, files = plan(self.cfg, self.ports, self.work, speakers)
        print(f"{self.prefix}  ·  {self.cfg['AVATAR_BACKEND']}  ·  {self.cfg['TTS_VOICE']}  ·  "
              f"会话上限 {self.cfg['MAX_SESSIONS']}")
        errors.extend(f"找不到命令 {name}" for name in ("systemd-run", "curl", "ss", "systemctl")
                      if not shutil.which(name))
        errors.extend(dict.fromkeys(package_errors(packages)))
        errors.extend(model_errors(files, self.cfg["TTS_BACKEND"]))
        if self.cfg["AVATAR_BACKEND"] != "livetalking":
            errors.extend(portrait_errors(commands["avatar"][0]))
        for role, command in commands.items():
            try:
                state = "已就绪" if self.check_role(role, command) else "未启动，端口空闲"
                print(f"{role:<9} {self.ports[role]:>5}  {state}")
            except (RuntimeError, OSError) as exc:
                errors.append(f"{role}：{exc}")
        try:
            if not os.access(self.smi, os.X_OK):
                raise RuntimeError("找不到 nvidia-smi，请检查 NVIDIA 驱动或 WSL GPU 支持")
            gpu = run(self.smi, "--query-gpu=name,memory.free,memory.total", "--format=csv,noheader,nounits")
            if not gpu:
                raise RuntimeError("未找到可用的 NVIDIA GPU")
            mode = "共享，显存不足时可能启动失败" if self.cfg["SHARE_GPU"] == "1" else "检查其他 GPU 进程"
            print(f"GPU（型号，可用/总计 MiB） {gpu}  [{mode}]")
            self.check_gpu()
        except (RuntimeError, OSError) as exc:
            errors.append(str(exc))
        if errors:
            raise RuntimeError("\n".join(errors) + "\n详见 docs/deployment/linux-rtx3060.md 和 docs/models.md")
        print("预检通过。已核对 Python 模块、模型文件与人物素材，未加载权重。", flush=True)
        return commands

    def launch(self, role, command, description):
        log = self.work / "logs" / f"{role}.log"
        cache = self.work / "cache"
        env = dict(PATH=f"{ROOT}/env/bin:/usr/local/bin:/usr/bin:/bin", TMPDIR=self.work / "tmp",
                   XDG_CACHE_HOME=cache, HF_HOME=cache / "hf", NUMBA_CACHE_DIR=cache / "numba",
                   TRITON_CACHE_DIR=cache / "triton", CUDA_CACHE_PATH=cache / "cuda",
                   HF_HUB_OFFLINE=1, PYTHONNOUSERSITE=1, PYTHONDONTWRITEBYTECODE=1,
                   OMP_NUM_THREADS=2, OPENBLAS_NUM_THREADS=2, PYTHONUNBUFFERED=1)
        run("systemd-run", "--user", "--collect", "--quiet", f"--description={description}",
            f"--unit={self.unit(role)}", f"--working-directory={REPO}",
            "-p", f"StandardOutput=append:{log}", "-p", f"StandardError=append:{log}", "-p", "UMask=0077",
            *(f"--setenv={k}={v}" for k, v in env.items()), *command)
        deadline = time.monotonic() + 240
        while time.monotonic() < deadline:
            info = self.info(role)
            if not info or info["Description"] != description or info["ActiveState"] not in ("activating", "active"):
                break
            if (data := self.health(role, info)) is not None:
                self.verify(role, data)
                return
            time.sleep(1)
        raise RuntimeError(f"{role} 未通过就绪检查，请查看 {log}")

    def start(self):
        commands = self.preflight()
        for folder in ("logs", "cache", "tmp"):
            (self.work / folder).mkdir(parents=True, exist_ok=True)
        if self.cfg["AVATAR_BACKEND"] == "ditto" and self.work != ROOT:
            link = self.work / "ditto-weights"
            if not link.exists():
                link.symlink_to(ROOT / "ditto-weights", target_is_directory=True)
        launch_id = uuid4()
        created = {}
        try:
            for role, command in commands.items():
                if self.check_role(role, command):
                    continue
                self.check_gpu()
                print(f"正在启动 {role} …", flush=True)
                created[role] = f"AvatarRT {role} {launch_id} {self.signature(command)}"
                self.launch(role, command, created[role])
            for role, command in commands.items():
                if not self.check_role(role, command):
                    raise RuntimeError(f"{role} 在启动期间已退出，请查看 {self.work}/logs/{role}.log")
        except BaseException:
            # A failed systemd-run can also mean the name was claimed by someone else.
            for role in reversed(created):
                try:
                    info = self.info(role)
                    if info and info["Description"] == created[role]:
                        run("systemctl", "--user", "stop", self.unit(role))
                except (OSError, RuntimeError) as exc:
                    print(f"{role} 未能回滚：{exc}", file=sys.stderr)
            raise
        print(f"服务已就绪  http://127.0.0.1:{self.ports['web']}/")

    def stop(self):
        # Verify all owners before modifying any service and recheck before stopping each one.
        for role in self.ports:
            self.info(role)
        for role in reversed(self.ports):
            info = self.info(role)
            if info and info["ActiveState"] in ("active", "activating", "reloading", "deactivating"):
                run("systemctl", "--user", "stop", self.unit(role))


def main():
    parser = argparse.ArgumentParser(description=__doc__, prog="scripts/rtx3060")
    parser.add_argument("action", choices=("doctor", "start", "status", "stop"),
                        help="doctor 只读检查配置、依赖、模型、端口、GPU 和服务归属")
    parser.add_argument("--env-file", type=Path, help="可选配置文件，环境变量优先")
    args = parser.parse_args()
    try:
        deployment = Deployment(settings(args.env_file))
        if args.action == "status":
            return deployment.status()
        if args.action == "doctor":
            deployment.preflight()
            return
        # The shared per-user lock also serializes competing GPU and port checks.
        os.umask(0o077)
        signal.signal(signal.SIGTERM, signal.default_int_handler)
        runtime = Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}"))
        with (runtime / "avatarrt-3060.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                parser.exit(1, "另一个 AvatarRT 启停操作正在执行\n")
            if args.action == "start":
                deployment.start()
            else:
                deployment.stop()
    except ValueError as exc:
        parser.error(str(exc))
    except (OSError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")
    except KeyboardInterrupt:
        parser.exit(130, "操作已取消\n")


if __name__ == "__main__":
    main()
