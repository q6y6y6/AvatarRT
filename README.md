# AvatarRT

AvatarRT 是一个面向实时数字人对话的模块化推理与交互框架。开启麦克风后，用户可以连续用普通话对话，浏览器同步播放合成语音和人物画面。播放中可以开口打断。

## 本机运行

使用 Python 3.12。启动前先准备 SenseVoice Small INT8 的 `model.int8.onnx` 和 `tokens.txt`，以及 Silero 的 `silero_vad.onnx`。下面以同一台 Apple Silicon Mac 上的 Qwen3、Qwen3-TTS 和 Wav2Lip256 为例。[SenseVoice 模型](https://k2-fsa.github.io/sherpa/onnx/sense-voice/pretrained.html) · [Silero VAD 权重](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx)

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 本机 Qwen3 对话

在 Apple Silicon Mac 上，可用 MLX-LM 运行已下载的 Qwen3-4B-Instruct-2507 4-bit 模型。安装时使用 MLX-LM 0.32.2。将命令中的模型目录替换为实际路径。[MLX-LM 服务文档](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/SERVER.md)

```sh
mlx_lm.server --host 127.0.0.1 --port 19190 --model /path/to/qwen3-4b-4bit
```

对话适配器发送当前问题和已播放完的会话历史，读取聊天补全接口的 SSE 增量文本，按可朗读的句段交给 TTS。兼容此请求和响应格式的模型服务可通过 `--llm-url` 和 `--llm-model` 接入。[HTTP 对话适配器](avatarrt/adapters/dialogue/http_dialogue.py)

## 本机 Qwen3-TTS

在 Apple Silicon Mac 上，准备 Qwen3-TTS 1.7B CustomVoice 6-bit 的 MLX 权重。在 AvatarRT 仓库旁创建独立的 Python 环境，启动语音合成服务。[MLX 权重](https://huggingface.co/mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-6bit) · [MLX Audio](https://github.com/Neywa-Labs/mlx-audio)

```sh
python3.12 -m venv ../avatarrt-tts-venv
../avatarrt-tts-venv/bin/python -m pip install 'mlx-audio[server]==0.6.4'
HF_HUB_OFFLINE=1 ../avatarrt-tts-venv/bin/python -m mlx_audio.server \
  --host 127.0.0.1 --port 19183 --log-dir /tmp/avatarrt-tts-logs
```

## 本机人物驱动

准备一段 25 fps、单人正脸的视频，以及 Wav2Lip256 和 S3FD 检测器权重。`--engine-root` 指向包含 `avatars/wav2lip` 的 LiveTalking 源码根目录。本示例验证的源码版本为 `c7269433a2b6ecebcd9342445d2ecc882c98b0da`。独立的人物服务加载这些模型组件，每次启动时从指定视频重新检测人脸并预热 MPS。[模型源码与权重入口](https://github.com/lipku/LiveTalking/tree/c7269433a2b6ecebcd9342445d2ecc882c98b0da) · [Wav2Lip 使用条款](https://github.com/Rudrabha/Wav2Lip#license-and-citation)

从 AvatarRT 仓库根目录启动。已经具备下列依赖时，可以直接用现有的模型环境。

```sh
python3.12 -m venv ../avatarrt-avatar-venv
../avatarrt-avatar-venv/bin/python -m pip install torch opencv-python-headless librosa aiohttp soxr tqdm
../avatarrt-avatar-venv/bin/python -m avatarrt.adapters.avatar.wav2lip_worker \
  --video /path/to/portrait.mp4 --engine-root /path/to/model-source \
  --weights /path/to/wav2lip256.pth --detector-weights /path/to/s3fd.pth
```

访问 <http://127.0.0.1:19184/health> 可查看服务是否就绪。替换视频时重启人物服务并修改 `--video`。替换人物驱动模型时，让新服务提供下列接口，再修改 AvatarRT 的 `--avatar-url`。

- `GET /idle.jpg` 返回待机 JPEG。
- `POST /render?start_frame=0` 以 `application/octet-stream` 接收单声道 22,050 Hz PCM16LE。以 `application/x-ndjson` 返回 `{"type":"frame","index":0,"jpeg":"..."}`，其中 JPEG 为 Base64，每个句段的索引从零开始。每 40 毫秒音频对应一帧，末尾不足 40 毫秒也返回一帧。成功时以 `{"type":"done","frames":1}` 结束，`frames` 为本次帧数。

## 启动 AvatarRT

保持上述三个服务运行。在 AvatarRT 的 Python 环境中启动框架，将命令中的路径替换为本地模型路径。首次语音合成会加载权重。

```sh
python -m avatarrt --port 8768 --avatar-url http://127.0.0.1:19184 \
  --llm-url http://127.0.0.1:19190/v1/chat/completions --llm-model default_model \
  --asr-model-dir /path/to/sensevoice --vad-model /path/to/silero_vad.onnx \
  --tts-url http://127.0.0.1:19183/v1/audio/speech \
  --tts-model /path/to/qwen3-tts --tts-voice Serena
```

在 Edge 打开 [AvatarRT](http://127.0.0.1:8768/)，点击「开启麦克风」并授权。说完一句后自然停顿，页面会显示普通话转写并自动提交。播放中可以开口打断，点击「关闭麦克风」可释放设备。停止运行时，在各服务的启动终端按 Ctrl+C。

合成适配器逐句请求单声道 PCM16 WAV，将音频转换为 22,050 Hz 后分块播放。兼容此请求和音频格式的合成服务可通过 `--tts-url`、`--tts-model` 和 `--tts-voice` 接入。[HTTP 合成适配器](avatarrt/adapters/tts/http_speech.py)

## 仓库结构

```text
avatarrt/
  __main__.py       启动与 WebSocket 路由
  session.py        会话、轮次和打断
  voice_input.py    麦克风输入的切段与转写调度
  adapters/
    contracts.py    模型接口和音频格式
    asr/            语音识别
    vad/            语音活动检测
    dialogue/       对话生成
    tts/            语音合成
    avatar/         人物驱动
  web/              浏览器界面、采音和播放
tests/              回归测试
configs/            预留的配置示例目录
assets/             预留的可公开演示素材目录
docs/               预留的架构与部署文档目录
```

- ASR 接收完整语段并返回转写，VAD 接收 16 kHz 音频帧并返回说话状态和已完成的语段。启动入口分别装配识别器和 VAD 工厂，每次开启收音时创建独立的 VAD 实例。替换其中一个只需实现对应接口并在启动入口装配。[模型接口](avatarrt/adapters/contracts.py)
- 对话适配器逐段返回文本，语音适配器产出 22,050 Hz 单声道 16 位小端 PCM。会话按句请求人物画面，把每帧 JPEG 与相同时间段的 PCM 成对交付。
- [会话核心](avatarrt/session.py) 为每个连接维护活动轮次，在取消后拒收迟到的推理结果，并在播放确认后保存最近八轮问答。关闭会话时会主动关闭支持 `aclose()` 的迭代器，最多等待一秒。异步适配器负责响应取消并释放本轮资源。
- 服务入口组装适配器，通过 WebSocket 传递问题、控制指令和媒体。流式对话适配器管理生成请求、句段交付和取消。[服务入口](avatarrt/__main__.py) · [流式对话适配器](avatarrt/adapters/dialogue/http_dialogue.py)
- [浏览器播放](avatarrt/web/app.js) 用 Web Audio 调度 PCM，并按同一播放时钟绘制对应画面。起播和断供后会累计约 320 毫秒音画再播放。浏览器回报播放位置，会话最多预送一秒音画。打断时清空缓冲、停止已安排的音源并恢复待机图，迟到的旧轮消息按轮次过滤。

模块装配参考 OpenAvatarChat 的 handler 机制，回复音频同时供播放与人物驱动的路径参考 LiveTalking。[OpenAvatarChat](https://github.com/HumanAIGC-Engineering/OpenAvatarChat) · [LiveTalking](https://github.com/lipku/LiveTalking)

## 验证

```sh
python -m unittest discover -s tests -v
```

测试覆盖轮次历史、样本偏移、适配器替换、迟到媒体和转写、语音切段、音频重采样、人物帧顺序、请求取消及错误后的下一轮恢复。
