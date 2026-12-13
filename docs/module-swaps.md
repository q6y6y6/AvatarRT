# 更换模型或服务

以下参数用于[独立网关](installation.md#连接已有服务)。可先在不同端口启动替换服务，检查就绪状态，再更改网关参数、重启并重新连接浏览器。使用 RTX 3060 启动脚本时，请按[配置变量表](deployment/linux-rtx3060.md#使用配置文件)选择内置后端。更换 ASR、VAD 或外部模型端点需单独启动网关。

| 模块 | 如何指定 |
| --- | --- |
| 语音识别（ASR） | `--asr sensevoice` 或 `--asr paraformer`，同时用 `--asr-model-dir` 指向包含 `model.int8.onnx` 和 `tokens.txt` 的目录。默认的 SenseVoice Small 按中文识别，默认对话和合成也面向中文。Paraformer 是另一种识别模型，可使用[中文小模型](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-paraformer-zh-small-2024-03-09.tar.bz2)。 |
| 语音活动检测（VAD） | `--vad silero` 或 `--vad ten`，用 `--vad-model` 指向相应权重。它负责判断开口和结束，框架通过 sherpa-onnx 运行检测和识别模型。[TEN 权重](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx) |
| 对话生成 | `--llm-url` 指向支持流式聊天补全的地址，`--llm-model` 填写服务提供的模型名。 |
| 语音合成（TTS） | `--tts-url`、`--tts-model`、`--tts-voice` 指定合成端点、模型和音色。用 `--tts-format` 选择 `wav`、`pcm` 或 `pcm-24k`。 |
| 人物驱动 | `--avatar-url` 指向人物服务，`--avatar-input` 选择该服务支持的输入方式。内置模型见[人物后端](avatar-backends.md)。 |

## 连接已有的语音合成服务

在[独立网关启动命令](installation.md#连接已有服务)中按上游格式选择一项。

| 参数 | 适用的语音响应 |
| --- | --- |
| `--tts-format wav` | 完整 WAV，单声道、有确定长度的 PCM16。适用于现有 VITS 和本地整句服务。 |
| `--tts-format pcm` | 内置 Qwen3-TTS 流式协议。连续 PCM16LE，原采样率由响应头 `X-PCM-Rate` 指明。 |
| `--tts-format pcm-24k` | [Speech API 格式](https://developers.openai.com/api/docs/guides/text-to-speech)的兼容端点。只发送 `input`、`model`、`voice` 和 `response_format=pcm`。服务应直接返回 24 kHz 单声道 PCM16LE，无文件头，类型为 `audio/pcm` 或 `application/octet-stream`。 |

需要授权时用[凭据文件](operations.md#外部模型凭据)。如服务支持多种预设音色，在启动参数中添加 `--tts-speakers` 后跟允许的音色名。网关为每个句段提交生成的回答，部署者应向用户说明语音由 AI 合成，以及哪些数据会传到外部服务。格式兼容不保证某一提供商的模型或端点一直可用。

## 使用 VITS 合成中文语音

VITS 是一种把文本转换成语音的端到端模型。仓库的 VITS 服务通过 sherpa-onnx 运行中文 AISHELL-3 多音色模型。

1. 下载并解压 [VITS AISHELL-3](https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-icefall-zh-aishell3.tar.bz2)，保留模型、词表和读音文件。
2. 从仓库根目录使用框架环境运行以下命令。若使用 Linux 指南的环境，将 `.venv/bin/python` 改为 `../env/bin/python`。

```sh
.venv/bin/python -m avatarrt.adapters.tts.vits.worker \
  --model-dir ../models/vits-icefall-zh-aishell3 --port 19185
```

框架启动时使用 `--tts-url http://127.0.0.1:19185/v1/audio/speech --tts-model vits-icefall-zh-aishell3 --tts-voice 66 --tts-format wav`。

## 使用 Wav2Lip 96

准备官方 SD-NOGAN TorchScript 模型文件。使用 [Apple Silicon 指南](deployment/apple-silicon.md)中的人物环境，从仓库根目录启动人物服务。

```sh
../avatarrt-avatar-venv/bin/python -m avatarrt.adapters.avatar.wav2lip.worker \
  --variant 96 --port 19186 --video ../assets/portrait.mp4 \
  --weights ../models/Wav2Lip-SD-NOGAN.pt \
  --detector-weights ../models/s3fd-619a316812.pth
```

启动框架时将 `--avatar-url` 设为 `http://127.0.0.1:19186`。省略 `--variant` 时使用 256 版。模型下载和使用条款见[官方发布](https://github.com/Rudrabha/Wav2Lip/tree/bac9a81e63ecc153202353372e5724b83d9e6322#getting-the-weights)。

## 接入自己的服务

查看[架构与服务接口](architecture.md)中的请求和响应格式。更换后用浏览器走一轮语音问答，再在播报中开口，确认转写、音画和打断均能工作。
