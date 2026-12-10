# 准备模型与人物素材

将 `models/` 和 `assets/` 放在 AvatarRT 仓库的上一级。下面列的是部署指南使用的文件名。下载模型时保留配置、分词文件和全部权重分片。模型和人物素材各自适用其使用条款。

| 用途 | 工作目录下的路径 | 来源 |
| --- | --- | --- |
| Linux 对话 | `models/Qwen3-1.7B/` | [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) |
| Linux 语音合成 | `models/Qwen3-TTS-12Hz-0.6B-CustomVoice/` | [Qwen3-TTS CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice) |
| Mac 对话 | `models/mac-llm/` | [Qwen3 4-bit MLX 权重](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit) |
| Mac 语音合成 | `models/mac-tts/` | [Qwen3-TTS 6-bit MLX 权重](https://huggingface.co/mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-6bit) |
| 语音识别 | `models/sensevoice-small-int8/model.int8.onnx` 和 `tokens.txt` | [SenseVoice Small INT8（中、英、粤、日、韩）](https://k2-fsa.github.io/sherpa/onnx/sense-voice/pretrained.html) |
| 说话检测 | `models/silero_vad.onnx` | [Silero VAD 权重](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx) |
| 人物驱动 | `models/wav2lip256.pth` | [Wav2Lip256 权重](https://drive.google.com/file/d/1wu6XUjFL9rF-0P2l44G6kpeapeY0cME7/view) |
| 人脸检测 | `models/s3fd-619a316812.pth` | [S3FD 权重](https://www.adrianbulat.com/downloads/python-fan/s3fd-619a316812.pth) |
| 初始人物 | `assets/portrait.mp4` | 自行准备有权使用的 25 fps 单人正脸 MP4，确保全程能看到一张清晰的脸。 |

Wav2Lip256 权重可用 SHA-256 校验，预期值为 `b22d7ac86295df667644b17254dc71250c2600b89e20403e90e58812450bc173`。

Linux 上可以使用 Hugging Face CLI 下载 Qwen 模型。

```sh
env/bin/python -m pip install huggingface_hub
env/bin/hf download Qwen/Qwen3-1.7B --local-dir models/Qwen3-1.7B
env/bin/hf download Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice \
  --local-dir models/Qwen3-TTS-12Hz-0.6B-CustomVoice
```

Mac 上的下载命令见 [Apple Silicon 部署指南](deployment/apple-silicon.md)。其他人物模型见[人物后端](avatar-backends.md)。随仓库分发的第三方推理代码和适用许可见[第三方声明](../THIRD_PARTY_NOTICES.md)。
