# 准备模型与人物素材

将 `models/` 和 `assets/` 放在 AvatarRT 仓库的上一级。下面列的是部署指南使用的文件名。下载模型时保留配置、分词文件和全部权重分片。模型和人物素材各自适用其使用条款。

| 用途 | 工作目录下的路径 | 来源 |
| --- | --- | --- |
| Linux 对话 | `models/Qwen3-1.7B/` | [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) |
| Linux 语音合成 | `models/Qwen3-TTS-12Hz-0.6B-CustomVoice/` | [Qwen3-TTS CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice) |
| Linux 可选 CPU 合成 | `models/vits-icefall-zh-aishell3/` | [VITS AISHELL-3](https://k2-fsa.github.io/sherpa/onnx/tts/pretrained_models/vits.html)，保留模型、词表、发音词典和 FST 文件 |
| Mac 对话 | `models/mac-llm/` | [Qwen3 4-bit MLX 权重](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit) |
| Mac 语音合成 | `models/mac-tts/` | [Qwen3-TTS 6-bit MLX 权重](https://huggingface.co/mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-6bit) |
| 语音识别 | `models/sensevoice-small-int8/model.int8.onnx` 和 `tokens.txt` | [SenseVoice Small INT8（默认按中文识别）](https://k2-fsa.github.io/sherpa/onnx/sense-voice/pretrained.html) |
| 说话检测 | `models/silero_vad.onnx` | [Silero VAD 权重](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx) |
| 人物驱动 | `models/wav2lip256.pth` | [Wav2Lip256 权重](https://drive.google.com/file/d/1wu6XUjFL9rF-0P2l44G6kpeapeY0cME7/view) |
| 人脸检测 | `models/s3fd-619a316812.pth` | [S3FD 权重](https://www.adrianbulat.com/downloads/python-fan/s3fd-619a316812.pth) |
| 初始人物 | `assets/portrait.mp4` | 自行准备有权使用的 25 fps 单人正脸 MP4，确保全程能看到一张清晰的脸。 |

Wav2Lip256 权重可用 SHA-256 校验，预期值为 `b22d7ac86295df667644b17254dc71250c2600b89e20403e90e58812450bc173`。

VITS 中文模型的[发布压缩包](https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-icefall-zh-aishell3.tar.bz2)在本次测试中的 SHA-256 为 `ab468db3a3308cdd861495e0db2f25d79418a0c00639f74944c7cdf5dd8c6ec1`。适用环境见 [RTX 部署指南](deployment/linux-rtx3060.md#可选的-cpu-中文合成)。

## 自动准备与离线校验

在 [RTX 3060 安装](deployment/linux-rtx3060.md)时加 `--fetch-models`，或单独使用以下命令。先手动准备 Wav2Lip256 权重与初始人物。脚本从 [Qwen3](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e)、[Qwen3-TTS](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice/tree/85e237c12c027371202489a0ec509ded67b5e4b5) 和 [SenseVoice](https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/tree/2365baeacb507f821a0c8120fcee3d484dba7a07) 的固定版本获取文件。其他来源见上表。人物素材不会上传到模型站点。

```sh
env/bin/python repo/scripts/prepare_models.py fetch
env/bin/python repo/scripts/prepare_models.py check
```

- `check` 只用 Python 3.12 标准库，离线逐一核对[参考文件摘要](../scripts/models.sha256)。完整匹配时返回 0，缺失或版本不同时返回 1，读取或下载失败时返回 2。使用自定义模型时，摘要不同不代表文件损坏。
- `fetch` 只补缺失文件，已存在且校验不符的文件会保留。下载前请确认有足够空间，避免在通话中执行。使用支持硬链接的本机目录。Linux 主环境包含 `huggingface_hub`，其他 Python 环境可能需要另行安装。
- 默认检查 Qwen 组合。使用 CPU 合成时给两条命令加 `--tts vits`。只安装网关可用 `--gateway-only`，只需 SenseVoice 和 Silero。目标目录默认是仓库旁的 `models/`，可用 `--models-dir` 指定。离线服务器可在联网电脑准备同一版本的目录，复制过去再运行 `check`。

## 准备人物视频

建议先用光线稳定、正面无遮挡、嘴部清晰的短视频。原片有多张脸、侧脸或镜头切换时，某些帧可能无法准备。使用有权处理的素材。如果视频帧率不符，可在工作目录用安装了 libx264 的 FFmpeg 生成新的 25 fps 文件。此命令只取前 30 秒，保留画面比例，去掉原声，目标文件存在时退出。

```sh
mkdir -p assets
ffmpeg -nostdin -n -i input.mp4 -map 0:v:0 -t 30 -an \
  -vf "fps=25,scale=trunc(iw/2)*2:trunc(ih/2)*2" \
  -c:v libx264 -pix_fmt yuv420p -movflags +faststart assets/portrait.mp4
```

启动前查看画面，确认人物在完整片段中始终可见。额外人物可在浏览器的[人物库](avatar-library.md)中添加。

## 手动下载

在 Linux 上也可用 Hugging Face CLI 逐个下载 Qwen 模型。

```sh
env/bin/python -m pip install huggingface_hub
env/bin/hf download Qwen/Qwen3-1.7B --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e --local-dir models/Qwen3-1.7B
env/bin/hf download Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice \
  --revision 85e237c12c027371202489a0ec509ded67b5e4b5 --local-dir models/Qwen3-TTS-12Hz-0.6B-CustomVoice
```

Mac 上的下载命令见 [Apple Silicon 部署指南](deployment/apple-silicon.md)。其他人物模型见[人物后端](avatar-backends.md)。随仓库分发的第三方推理代码和适用许可见[第三方声明](../THIRD_PARTY_NOTICES.md)。
