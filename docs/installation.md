# 安装和测试语音网关

已有对话、语音合成和人物驱动服务时，可以单独安装网关。网关包含浏览器界面、麦克风语音检测与识别、会话和媒体调度。基础安装无需 PyTorch、OpenCV、CUDA 或 Node.js。模型权重和人物素材需要单独准备。

如果要在本机同时运行推理服务，请直接按 [Linux / RTX 3060](deployment/linux-rtx3060.md) 或 [Apple Silicon](deployment/apple-silicon.md) 部署。

## 从源码安装

在仓库根目录执行以下命令，使用 Python 3.12 和独立虚拟环境。

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install .
avatarrt --help
```

`avatarrt` 与 `python -m avatarrt` 使用同一入口。修改源码时可以改用 `python -m pip install -e .`。已有部署仍可通过 `python -m pip install -r requirements.txt` 只安装依赖，在仓库根目录运行模块。构建 wheel 时也从该文件读取依赖约束。

需要在网关将 JPEG 转为 VP8 时，改用 `python -m pip install '.[vp8]'` 并添加 `--video-codec vp8`。此模式要求 PyAV 提供 MJPEG 解码和 libvpx 编码。默认 JPEG 模式无需 PyAV。

## 连接已有服务

如果还没有识别和检测模型，以下命令仅下载网关所需文件。运行网关本身无需下载工具。

```sh
python -m pip install huggingface_hub
python scripts/prepare_models.py fetch --gateway-only
```

示例假设上游已分别在 19381、19382 和 19383 端口运行，TTS 支持流式 PCM，人物驱动提供流式接口。按[模型清单](models.md)准备识别模型目录和 VAD 文件，并按实际部署替换路径、地址、模型名与音色。

```sh
avatarrt \
  --asr-model-dir ../models/sensevoice-small-int8 --vad-model ../models/silero_vad.onnx \
  --llm-url http://127.0.0.1:19381/v1/chat/completions --llm-model Qwen3-1.7B \
  --tts-url http://127.0.0.1:19382/v1/audio/speech \
  --tts-model Qwen3-TTS-12Hz-0.6B-CustomVoice --tts-voice Serena --tts-format pcm \
  --avatar-url http://127.0.0.1:19383 --avatar-input stream
```

网关默认监听本机 8765 端口。打开[就绪检查](http://127.0.0.1:8765/ready)确认上游可用，再进入[通话页](http://127.0.0.1:8765/)，点击“开启麦克风”并授权。对话和合成服务默认探测各自的 `/health`，可用 `--llm-health-url` 和 `--tts-health-url` 指定其他地址。整句服务使用 `--tts-format wav` 和 `--avatar-input phrase`。接口约定见[架构文档](architecture.md)。

## 开发验证

在仓库根目录运行 Python 测试。浏览器逻辑测试使用 Node.js 24，无需安装 npm 依赖。

```sh
python -m pip install ruff==0.17.7
ruff check .
python -m unittest discover -s tests -v
node --test tests/*.mjs
```

基础环境会跳过依赖人物渲染库的测试。单独安装 `opencv-python-headless` 后可运行人物库和画面贴回测试。完整渲染器验证需要对应的[人物后端环境](avatar-backends.md)。

在具备 PyTorch、Transformers 及可用 NVIDIA 显卡的独立环境中，可设置 `AVATARRT_TEST_CUDA=1` 再跑 Python 测试，额外检查小模型解码的 CUDA 图一致性。真实模型吞吐需单独[测量](performance.md)。

发布前可在独立环境中检查安装包。`-I` 隔离当前源码目录，测试会比对 Python 模块、许可和声明，并通过临时本机 HTTP 服务读取首页及全部界面资源。此检查无需模型或运行中的推理服务。

```sh
work=$(mktemp -d)
python -m pip wheel --no-deps --wheel-dir "$work" .
python -m venv "$work/env"
"$work/env/bin/python" -m pip install "$work"/*.whl
"$work/env/bin/python" -m pip check
"$work/env/bin/avatarrt" --help
"$work/env/bin/python" -I -m avatarrt --help
"$work/env/bin/python" -I tests/check_wheel.py -v
```
