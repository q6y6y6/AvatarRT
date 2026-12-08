# 本机部署

## 环境准备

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

对话适配器发送当前问题和已播放完的会话历史，读取聊天补全接口的 SSE 增量文本，按可朗读的句段交给 TTS。兼容此请求和响应格式的模型服务可通过 `--llm-url` 和 `--llm-model` 接入。[HTTP 对话适配器](../avatarrt/adapters/dialogue/http_dialogue.py)

## 本机 Qwen3-TTS

在 Apple Silicon Mac 上，准备 Qwen3-TTS 1.7B CustomVoice 6-bit 的 MLX 权重。在 AvatarRT 仓库旁创建独立的 Python 环境，启动语音合成服务。[MLX 权重](https://huggingface.co/mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-6bit) · [MLX Audio](https://github.com/Neywa-Labs/mlx-audio)

```sh
python3.12 -m venv ../avatarrt-tts-venv
../avatarrt-tts-venv/bin/python -m pip install 'mlx-audio[server]==0.6.4'
HF_HUB_OFFLINE=1 ../avatarrt-tts-venv/bin/python -m mlx_audio.server \
  --host 127.0.0.1 --port 19183 --log-dir /tmp/avatarrt-tts-logs
```

## 本机人物驱动

准备一段 25 fps、单人正脸的视频，以及 Wav2Lip256 和 S3FD 检测器权重。`--engine-root` 指向包含 `avatars/wav2lip` 的 LiveTalking 源码根目录。本示例验证的源码版本为 `c7269433a2b6ecebcd9342445d2ecc882c98b0da`。人物服务在系统临时目录缓存缩放后的 JPEG，运行期间需要保留相应磁盘空间，正常退出时释放。服务按批读取人物帧并加载这些模型组件，每次启动时从指定视频重新检测人脸并预热 MPS。[模型源码与权重入口](https://github.com/lipku/LiveTalking/tree/c7269433a2b6ecebcd9342445d2ecc882c98b0da) · [Wav2Lip 使用条款](https://github.com/Rudrabha/Wav2Lip#license-and-citation)

从 AvatarRT 仓库根目录启动。已经具备下列依赖时，可以直接用现有的模型环境。

```sh
python3.12 -m venv ../avatarrt-avatar-venv
../avatarrt-avatar-venv/bin/python -m pip install torch opencv-python-headless librosa aiohttp soxr tqdm
../avatarrt-avatar-venv/bin/python -m avatarrt.adapters.avatar.wav2lip_worker \
  --video /path/to/portrait.mp4 --engine-root /path/to/model-source \
  --weights /path/to/wav2lip256.pth --detector-weights /path/to/s3fd.pth
```

访问 <http://127.0.0.1:19184/health> 可查看服务是否就绪。替换视频时，用新的 `--video` 路径重启人物服务，再刷新已经打开的通话页面以加载新人物。

## 启动 AvatarRT

保持上述三个服务运行。在 AvatarRT 的 Python 环境中启动框架，将命令中的路径替换为本地模型路径。首次语音合成会加载权重。

```sh
python -m avatarrt --port 8768 --avatar-url http://127.0.0.1:19184 \
  --llm-url http://127.0.0.1:19190/v1/chat/completions --llm-model default_model \
  --asr-model-dir /path/to/sensevoice --vad-model /path/to/silero_vad.onnx \
  --tts-url http://127.0.0.1:19183/v1/audio/speech \
  --tts-model /path/to/qwen3-tts --tts-voice Serena
```

在 Edge 打开 [AvatarRT](http://127.0.0.1:8768/)，点击「开启麦克风」并授权。说完一句后自然停顿，框架会转写语音并自动提交问题。点击「对话记录」可以查看本次通话的转写和回答。播放中可以开口打断。「麦克风静音」释放麦克风，当前回答继续播放。「结束对话」停止收音和播放，再次选择「开始新对话」会建立新的会话。停止运行时，在各服务的启动终端按 Ctrl+C。

合成适配器逐句请求单声道 PCM16 WAV，将音频转换为 22,050 Hz 后分块播放。兼容此请求和音频格式的合成服务可通过 `--tts-url`、`--tts-model` 和 `--tts-voice` 接入。[HTTP 合成适配器](../avatarrt/adapters/tts/http_speech.py)
