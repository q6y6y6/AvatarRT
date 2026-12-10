# 准备模型与人物素材

从仓库上一级（工作区根目录）准备文件。Linux 启动脚本按下表查找；Mac 命令接受绝对路径。Hugging Face 仓库要下载完整快照，包括配置、分词器和所有权重分片。Mac 可使用部署指南创建的 MLX-LM 环境中的 `hf`；Linux 可使用 `env/bin/hf`。下表链接同时提供模型卡或上游使用说明，发布人物或模型前请核对各自条款。

Linux 在线安装完成后，在工作区根目录下载两套 Qwen 权重。Mac 的下载命令见[本机部署指南](local-setup.md)。

```sh
env/bin/hf download Qwen/Qwen3-1.7B --local-dir models/Qwen3-1.7B
env/bin/hf download Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice --local-dir models/Qwen3-TTS-12Hz-0.6B-CustomVoice
```

| 用途 | Linux 目标或 Mac 示例路径 | 获取方式 |
| --- | --- | --- |
| Linux 对话、合成 | models/Qwen3-1.7B、models/Qwen3-TTS-12Hz-0.6B-CustomVoice | [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B)、[Qwen3-TTS](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice) |
| Mac 对话、合成 | models/mac-llm、models/mac-tts | [MLX Qwen3 4-bit](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit)、[MLX CustomVoice 6-bit](https://huggingface.co/mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-6bit) |
| 识别 | models/sensevoice-small-int8/ | 从 [SenseVoice 官方说明](https://k2-fsa.github.io/sherpa/onnx/sense-voice/pretrained.html)选择 2024-07-17 中英粤日韩模型，解包后将 model.int8.onnx 和 tokens.txt 放在该目录 |
| 语音活动检测 | models/silero_vad.onnx | [sherpa-onnx 发布文件](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx) |
| 人物网络 | models/wav2lip256.pth | [LiveTalking 权重下载说明](https://github.com/lipku/LiveTalking/blob/c7269433a2b6ecebcd9342445d2ecc882c98b0da/README.md)，选 [wav2lip256.pth](https://drive.google.com/file/d/1wu6XujFL9rF-0P2l44G6kpeapeY0cME7/view)（已测文件 SHA-256 为 `b22d7ac86295df667644b17254dc71250c2600b89e20403e90e58812450bc173`）；参阅 [Wav2Lip 使用限制](https://github.com/Rudrabha/Wav2Lip#license-and-citation) |
| 检测器 | models/s3fd-619a316812.pth | [上游检测器权重](https://www.adrianbulat.com/downloads/python-fan/s3fd-619a316812.pth)，[上游项目](https://github.com/1adrianb/face-alignment) |
| 人物视频 | assets/portrait.mp4 | 使用自己有权使用的 25 fps 单人正脸视频，保证面部始终清晰可见 |

人物服务需加载固定版本的模型源码。在工作区根目录运行以下命令。保留上游许可证。

```sh
git clone https://github.com/lipku/LiveTalking.git engine
git -C engine checkout --detach c7269433a2b6ecebcd9342445d2ecc882c98b0da
```
