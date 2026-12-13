# 在 Apple Silicon Mac 上部署

在带 M 系列芯片的 Mac 上运行对话、合成和人物服务。以下依赖面向 macOS 14 及以上、arm64 版 Python 3.12、Git 和可用的 PyTorch MPS。先用 `xcode-select -p` 确认已安装命令行工具，缺少时运行 `xcode-select --install`，以便编译语音服务的 `webrtcvad` 依赖。浏览器需要麦克风权限。

## 准备工作区

在一个新的工作目录中运行以下命令，然后按[模型与人物素材清单](../models.md)准备权重和视频。后续命令均从 AvatarRT 仓库根目录执行。

```sh
git clone https://github.com/q6y6y6/AvatarRT.git repo
cd repo
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## 启动对话

在独立终端准备识别模型和语音检测权重，然后启动对话服务。`--gateway-only` 只补齐缺失的网关模型，已有不同版本时会提示核对。

```sh
python3.12 -m venv ../avatarrt-llm-venv
../avatarrt-llm-venv/bin/python -m pip install mlx-lm==0.32.2
../avatarrt-llm-venv/bin/python scripts/prepare_models.py fetch --gateway-only
../avatarrt-llm-venv/bin/hf download mlx-community/Qwen3-4B-Instruct-2507-4bit --local-dir ../models/mac-llm
../avatarrt-llm-venv/bin/mlx_lm.server --host 127.0.0.1 --port 19190 --model ../models/mac-llm
```

## 启动语音合成

在另一个终端启动语音合成服务。

```sh
python3.12 -m venv ../avatarrt-tts-venv
../avatarrt-tts-venv/bin/python -m pip install 'mlx-audio[server]==0.6.4'
../avatarrt-llm-venv/bin/hf download mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-6bit --local-dir ../models/mac-tts
HF_HUB_OFFLINE=1 ../avatarrt-tts-venv/bin/python -m mlx_audio.server \
  --host 127.0.0.1 --port 19183 --log-dir /tmp/avatarrt-tts-logs
```

## 启动人物驱动

准备 25 fps 的单人正脸 MP4、Wav2Lip256 权重和 S3FD 人脸检测权重。在独立终端启动人物服务。

```sh
python3.12 -m venv ../avatarrt-avatar-venv
../avatarrt-avatar-venv/bin/python -m pip install torch==2.9.1 opencv-python-headless==4.13.0.92 librosa==1.0.0 aiohttp soxr
../avatarrt-avatar-venv/bin/python -c 'import torch; assert torch.backends.mps.is_available()'
../avatarrt-avatar-venv/bin/python -m avatarrt.adapters.avatar.wav2lip.worker \
  --video ../assets/portrait.mp4 --weights ../models/wav2lip256.pth \
  --detector-weights ../models/s3fd-619a316812.pth
```

## 开始通话

保持三个模型服务运行，从仓库根目录启动网页服务。

```sh
.venv/bin/python -m avatarrt --port 8768 --avatar-url http://127.0.0.1:19184 \
  --llm-health-url http://127.0.0.1:19190/v1/models --tts-health-url http://127.0.0.1:19183/openapi.json \
  --llm-url http://127.0.0.1:19190/v1/chat/completions --llm-model default_model \
  --asr-model-dir ../models/sensevoice-small-int8 --vad-model ../models/silero_vad.onnx \
  --tts-url http://127.0.0.1:19183/v1/audio/speech \
  --tts-model "$PWD/../models/mac-tts" --tts-voice Serena
```

此示例只开放 Serena 音色。打开 [AvatarRT](http://127.0.0.1:8768/)，点击“开启麦克风”并允许收音。说一句话后停顿，查看“对话记录”中的转写，确认回答的声音与口型同步。在播报中问下一句，确认旧回答停止、新回答开始。换人物见[人物库指南](../avatar-library.md)。

## 检查与停止

| 服务 | 检查地址 |
| --- | --- |
| 对话 | <http://127.0.0.1:19190/v1/models> |
| 合成 | <http://127.0.0.1:19183/openapi.json> |
| 人物 | <http://127.0.0.1:19184/health> |

合成服务在第一轮回答时加载权重。遇到错误，查看对应服务的终端输出。如果端口被占用，可用 `lsof -nP -iTCP:19183 -sTCP:LISTEN` 查询占用进程，将示例端口换成报错端口。结束使用时在各启动终端按 Ctrl+C。
