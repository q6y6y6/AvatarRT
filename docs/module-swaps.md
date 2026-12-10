# 更换模型或服务

先按[部署指南](../README.md#部署)启动框架。在原框架启动命令中修改对应参数，然后重启框架和浏览器会话。单独启动的模型服务可以在不同端口并行准备。

| 模块 | 如何指定 |
| --- | --- |
| 语音识别（ASR） | `--asr sensevoice` 或 `--asr paraformer`，同时用 `--asr-model-dir` 指向包含 `model.int8.onnx` 和 `tokens.txt` 的目录。SenseVoice Small 是默认的多语种模型。Paraformer 是另一种识别模型，可使用[中文小模型](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-paraformer-zh-small-2024-03-09.tar.bz2)。 |
| 语音活动检测（VAD） | `--vad silero` 或 `--vad ten`，用 `--vad-model` 指向相应权重。它负责判断开口和结束，框架通过 sherpa-onnx 运行检测和识别模型。[TEN 权重](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx) |
| 对话生成 | `--llm-url` 指向支持流式聊天补全的地址，`--llm-model` 填写服务提供的模型名。 |
| 语音合成（TTS） | `--tts-url`、`--tts-model`、`--tts-voice` 指定合成端点、模型和音色。用 `--tts-format` 选择 WAV 或流式 PCM。 |
| 人物驱动 | `--avatar-url` 指向人物服务，`--avatar-input` 选择该服务支持的输入方式。内置模型见[人物后端](avatar-backends.md)。 |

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
