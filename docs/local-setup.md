# 本机部署

## 环境准备

需要 Apple Silicon、可用的 MPS、Git 和 Python 3.12。在空目录运行 `git clone https://github.com/q6y6y6/AvatarRT.git repo && cd repo`。本轮在 macOS 27.2.1 上验证。安装前用 `sw_vers -productVersion` 检查系统版本，用 `python3.12 -c "import platform; print(platform.machine())"` 检查解释器架构是否为 arm64。较旧系统可能没有适配的 MLX Metal 安装包。各服务在独立终端中从 repo 根目录运行。本指南使用 Qwen3、Qwen3-TTS 和 Wav2Lip256。[SenseVoice 模型](https://k2-fsa.github.io/sherpa/onnx/sense-voice/pretrained.html) · [Silero VAD 权重](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx)

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

按[模型与人物素材清单](models.md)在 repo 的上一级准备文件。以下命令均从 repo 根目录执行。

## 本机 Qwen3 对话

在 Apple Silicon Mac 上，可用 MLX-LM 运行已下载的 Qwen3-4B-Instruct-2507 4-bit 模型。安装时使用 MLX-LM 0.32.2。[MLX-LM 服务文档](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/SERVER.md)

```sh
python3.12 -m venv ../avatarrt-llm-venv
../avatarrt-llm-venv/bin/python -m pip install mlx-lm==0.32.2
../avatarrt-llm-venv/bin/hf download mlx-community/Qwen3-4B-Instruct-2507-4bit --local-dir ../models/mac-llm
../avatarrt-llm-venv/bin/mlx_lm.server --host 127.0.0.1 --port 19190 --model ../models/mac-llm
```

对话适配器发送当前问题和已播放完的会话历史，读取聊天补全接口的 SSE 增量文本，按可朗读的句段交给 TTS。兼容此请求和响应格式的模型服务可通过 `--llm-url` 和 `--llm-model` 接入。[HTTP 对话适配器](../avatarrt/adapters/dialogue/http_dialogue.py)

## 本机 Qwen3-TTS

在 Apple Silicon Mac 上，准备 Qwen3-TTS 1.7B CustomVoice 6-bit 的 MLX 权重。在 AvatarRT 仓库旁创建独立的 Python 环境，启动语音合成服务。[MLX 权重](https://huggingface.co/mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-6bit) · [MLX Audio](https://github.com/Blaizzy/mlx-audio)

```sh
python3.12 -m venv ../avatarrt-tts-venv
../avatarrt-tts-venv/bin/python -m pip install 'mlx-audio[server]==0.6.4'
../avatarrt-llm-venv/bin/hf download mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-6bit --local-dir ../models/mac-tts
HF_HUB_OFFLINE=1 ../avatarrt-tts-venv/bin/python -m mlx_audio.server \
  --host 127.0.0.1 --port 19183 --log-dir /tmp/avatarrt-tts-logs
```

## 本机人物驱动

准备一段 25 fps、单人正脸的视频，以及 Wav2Lip256 和 S3FD 检测器权重。`--engine-root` 指向包含 `avatars/wav2lip` 的 LiveTalking 源码根目录。本示例验证的源码版本为 `c7269433a2b6ecebcd9342445d2ecc882c98b0da`。人物服务在系统临时目录缓存缩放后的 JPEG，运行期间需要保留相应磁盘空间，正常退出时释放。服务按批读取人物帧并加载这些模型组件，每次启动时从指定视频重新检测人脸并预热 MPS。[模型源码与权重入口](https://github.com/lipku/LiveTalking/tree/c7269433a2b6ecebcd9342445d2ecc882c98b0da) · [Wav2Lip 使用条款](https://github.com/Rudrabha/Wav2Lip#license-and-citation)

从 AvatarRT 仓库根目录启动。已经具备下列依赖时，可以直接用现有的模型环境。

```sh
python3.12 -m venv ../avatarrt-avatar-venv
../avatarrt-avatar-venv/bin/python -m pip install torch==2.9.1 opencv-python-headless librosa==1.0.0 aiohttp soxr tqdm
../avatarrt-avatar-venv/bin/python -m avatarrt.adapters.avatar.wav2lip_worker \
  --video ../assets/portrait.mp4 --engine-root ../engine \
  --weights ../models/wav2lip256.pth --detector-weights ../models/s3fd-619a316812.pth
```

访问 <http://127.0.0.1:19184/health> 可查看服务是否就绪。替换视频时，用新的 `--video` 路径重启人物服务，再刷新已经打开的通话页面以加载新人物。

## 启动 AvatarRT

保持上述三个服务运行。在 AvatarRT 的 Python 环境中启动框架，首次语音合成会加载权重。本轮实测冷启动的第一次提问约 32 秒后开始播放。若页面显示「本轮失败」，查看对应模型服务的终端错误。

```sh
.venv/bin/python -m avatarrt --port 8768 --avatar-url http://127.0.0.1:19184 \
  --llm-url http://127.0.0.1:19190/v1/chat/completions --llm-model default_model \
  --asr-model-dir ../models/sensevoice-small-int8 --vad-model ../models/silero_vad.onnx \
  --tts-url http://127.0.0.1:19183/v1/audio/speech \
  --tts-model "$PWD/../models/mac-tts" --tts-voice Serena
```

在 Edge 打开 [AvatarRT](http://127.0.0.1:8768/)，点击「开启麦克风」并授权。说完一句后自然停顿，框架会转写语音并自动提交问题。点击「对话记录」可以查看本次通话的转写和回答。播放中可以开口打断。「麦克风静音」释放麦克风，当前回答继续播放。「结束对话」停止收音和播放，再次选择「开始新对话」会建立新的会话。停止运行时，在各服务的启动终端按 Ctrl+C。

合成适配器逐句请求单声道 PCM16 WAV，将音频转换为 22,050 Hz 后分块播放。兼容此请求和音频格式的合成服务可通过 `--tts-url`、`--tts-model` 和 `--tts-voice` 接入。[HTTP 合成适配器](../avatarrt/adapters/tts/http_speech.py)

## 就绪检查与重启

在另一个终端用 `curl -f http://127.0.0.1:19190/v1/models` 检查对话服务，用 `curl -f http://127.0.0.1:19183/openapi.json` 检查合成 HTTP 服务，用 `curl -f http://127.0.0.1:19184/health` 检查人物服务。合成 HTTP 就绪后，首次真实回答仍需加载音色模型。若提示地址被占用，用 `lsof -nP -iTCP:19183 -sTCP:LISTEN` 核对相应端口及其进程，不要停止他人的服务。启动失败可在本次启动的终端按 Ctrl+C，修正报错路径后重试。

连续问三个问题，其中一次在播报中插话，核对转写、回答、人物口型和旧音停止。依次在本次启动的 Web、人物、合成、对话终端按 Ctrl+C，再按原顺序启动并复测。
