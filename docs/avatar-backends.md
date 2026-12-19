# 选择人物驱动

人物驱动负责根据合成语音生成口型画面。部署脚本默认使用 Wav2Lip256。需要其他模型时，先准备对应的环境和权重，再用下面的命令切换。

| 后端 | 适用环境 | 所需文件 |
| --- | --- | --- |
| Wav2Lip256 | Apple Silicon MPS、Linux CUDA | Wav2Lip256 和 S3FD 权重 |
| MuseTalk 1.5 | Linux CUDA | MuseTalk、VAE、Whisper 和 S3FD 权重 |
| Ditto | Linux CUDA、TensorRT 10 | Ditto 配置、模型权重和为当前显卡生成的引擎 |
| [LiveTalking](livetalking.md) | Linux CUDA、TensorRT 10 | 外部 LiveTalking 表情版本、Ditto 引擎、已注册的八种表情素材 |

LiveTalking 直接使用配置选中的表情素材，关闭视频人物库。安装和试用步骤见[按句段控制表情](livetalking.md)。

以下命令从 [Linux RTX 3060 部署工作目录](deployment/linux-rtx3060.md)执行。切换后打开人物库，按当前后端准备要使用的视频。人物原片可以复用，准备状态按后端保存。 [人物库](avatar-library.md)

## MuseTalk 1.5

在独立环境中安装 MuseTalk 所需的软件包。默认采用 `stable` 配置。3060 单卡上如需长时间通话，建议先配置下面的 TensorRT 解码和实时模式，再按[同机实测](performance.md)验证连续播放。

```sh
python3.12 -m venv musetalk-env
musetalk-env/bin/python -m pip install torch==2.9.1 torchvision==0.24.1 \
  --index-url https://download.pytorch.org/whl/cu126
musetalk-env/bin/python -m pip install diffusers==0.43.0 transformers==5.22.2 \
  accelerate==1.15.0 opencv-python-headless==4.10.0.84 aiohttp==3.14.5 soxr==1.1.0 \
  scipy==1.15.0 soundfile
```

在 `musetalk-models/` 下准备以下目录。S3FD 权重使用[模型清单](models.md)中的路径。

| 子目录 | 必需文件 | 来源 |
| --- | --- | --- |
| `musetalkV15/` | `musetalk.json`、`unet.pth` | [MuseTalk 1.5](https://huggingface.co/TMElyralab/MuseTalk) |
| `sd-vae/` | `config.json`、`diffusion_pytorch_model.safetensors` | [VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse) |
| `whisper/` | `config.json`、`preprocessor_config.json`、`pytorch_model.bin` 或 `model.safetensors` | [Whisper Tiny](https://huggingface.co/openai/whisper-tiny) |

```sh
repo/scripts/rtx3060 stop
AVATARRT_AVATAR_BACKEND=musetalk repo/scripts/rtx3060 start
repo/scripts/rtx3060 status
```

### 在本机加速四帧 VAE 解码

停止服务后，在当前显卡上构建一次 FP16 解码引擎。下面使用 CUDA 12 和 RTX 3060。安装 TensorRT 时除了 PyPI，还需要访问 [NVIDIA 的 wheel 仓库](https://pypi.nvidia.com/tensorrt-cu12-libs/)或提前下载离线库。命名实例如 `studio`，请将 `--cache` 路径改为 `../instances/studio/cache/musetalk/engines`。

```sh
repo/scripts/rtx3060 stop
musetalk-env/bin/python -m pip install 'tensorrt-cu12==10.13.3.9' onnx==1.19.1
(
  cd repo
  ../musetalk-env/bin/python -m avatarrt.adapters.avatar.musetalk.decoder \
    --models ../musetalk-models/sd-vae --cache ../cache/musetalk/engines
)
AVATARRT_AVATAR_BACKEND=musetalk repo/scripts/rtx3060 start
curl -fsS http://127.0.0.1:19383/health
```

健康信息中的 `vae_decoder` 显示 `tensorrt` 时，四帧批次由引擎解码，默认配置下一到三帧的尾段由 PyTorch 解码。引擎按 VAE 权重、配置、GPU 和 TensorRT 版本匹配。要切回 PyTorch，停服后将构建命令打印的 `.engine` 文件移出缓存目录，再启动服务。

### 实时模式

`AVATARRT_PLAYBACK_PROFILE=realtime` 为 MuseTalk 预热并捕获 Whisper 和 UNet 的 CUDA 图，直接启动人物服务时使用 `--cuda-graph`。一到三帧的尾段补齐到四帧批量，解码后只发送有效帧。可与前述 VAE 引擎一起使用。选择 CPU 合成可以给人物渲染留出更多 GPU 时间。

```sh
repo/scripts/rtx3060 stop
AVATARRT_AVATAR_BACKEND=musetalk AVATARRT_TTS_BACKEND=vits \
  AVATARRT_PLAYBACK_PROFILE=realtime repo/scripts/rtx3060 start
curl -fsS http://127.0.0.1:19383/health
```

先准备 [VITS 权重](deployment/linux-rtx3060.md#可选的-cpu-中文合成)。检查 `cuda_graph` 为 `true`、`vae_decoder` 为 `tensorrt`。长回答出现断点时可以打开 [320 ms 缓冲的通话页](http://127.0.0.1:19380/?buffer_ms=320) 再测一次。

## Ditto

创建 `ditto-env/`，安装 CUDA 版 PyTorch 和适用于本机驱动的 TensorRT 10。以下命令使用 CUDA 12.6 版 PyTorch 与 TensorRT 10.13.3.9。

```sh
python3.12 -m venv ditto-env
ditto-env/bin/python -m pip install torch==2.9.1 \
  --index-url https://download.pytorch.org/whl/cu126
ditto-env/bin/python -m pip install 'tensorrt-cu12==10.13.3.9' cuda-python \
  onnx==1.19.1 onnxruntime-gpu==1.19.2 mediapipe==0.10.21 \
  numpy==1.26.4 jax==0.7.1 opencv-contrib-python==4.10.0.84 \
  filetype imageio imageio-ffmpeg scikit-image einops 'scipy==1.15.0' aiohttp soxr
```

该环境按 MediaPipe 的要求使用 NumPy 1.x，不要与其他环境的 OpenCV 混装。可运行 `ditto-env/bin/python -c 'import cv2, mediapipe, tensorrt'`，按错误提示补齐系统运行库。

从 [Ditto 模型页](https://huggingface.co/digital-avatar/ditto-talkinghead)下载以下文件，保留子目录。使用来源可信的配置和权重。

- `ditto-weights/ditto_cfg/v0.4_hubert_cfg_pytorch.pkl`
- `ditto-weights/ditto_pytorch/`，包含 `models/` 和 `aux_models/` 的全部文件
- `ditto-weights/ditto_onnx/warp_network.onnx`

从干净的模型目录开始时，先停止部署服务，再为当前显卡和 TensorRT 版本构建引擎。构建会占用显卡，也会临时导出 ONNX 文件。

```sh
repo/scripts/rtx3060 stop
(
  cd repo
  ../ditto-env/bin/python -m avatarrt.adapters.avatar.ditto.build_engines \
    --models ../ditto-weights
)
AVATARRT_AVATAR_BACKEND=ditto repo/scripts/rtx3060 start
repo/scripts/rtx3060 status
```

构建产物保存在 `ditto-weights/warp_hybrid_engines/` 和 `ditto-weights/warp_b10_engines/`。更换显卡或 TensorRT 版本后重新构建。

### 加速 Ditto 运动模型

在 RTX 3060 上可用 TensorRT 运行 LMDM。下载[官方 LMDM ONNX](https://huggingface.co/digital-avatar/ditto-talkinghead/blob/main/ditto_onnx/lmdm_v0.4_hubert.onnx)，放到 `ditto-weights/ditto_onnx/`，然后在目标显卡单独构建。已有的 warp 和 decoder 引擎可继续使用。

```sh
repo/scripts/rtx3060 stop
(
  cd repo
  ../ditto-env/bin/python -m avatarrt.adapters.avatar.ditto.build_engines \
    --models ../ditto-weights --lmdm-only
)
AVATARRT_AVATAR_BACKEND=ditto repo/scripts/rtx3060 start
curl -fsS http://127.0.0.1:19383/health
```

健康接口的 `motion_backend` 应为 `tensorrt`。要恢复 PyTorch，停服后将 `ditto-weights/lmdm_v0.4_hubert_fp16_trt10.engine` 移出模型目录，再按原命令启动。更换 GPU 或 TensorRT 版本后应在本机重建。[同机复测](rtx3060-render-check.md)

### 单独选择解码批量

运动模型每次仍产生十帧。默认解码器一次处理十帧；需要比较更早交付画面与整句吞吐时，可从同一份官方 `decoder.pth` 构建较小的静态解码器。以下命令在目标 GPU 上单独构建五帧版本，原引擎保留。

```sh
repo/scripts/rtx3060 stop
(
  cd repo
  ../ditto-env/bin/python -m avatarrt.adapters.avatar.ditto.build_engines \
    --models ../ditto-weights --decoder-only 5
)
AVATARRT_AVATAR_BACKEND=ditto AVATARRT_DITTO_DECODER_BATCH=5 repo/scripts/rtx3060 start
curl -fsS http://127.0.0.1:19383/health
```

可选批量为 1、5、10。构建和启动应使用相同数值，健康接口返回 `decoder_batch`。每次只加载一个解码器。要恢复默认值，停止服务后用 `AVATARRT_AVATAR_BACKEND=ditto repo/scripts/rtx3060 start` 启动。直接启动人物 worker 时对应选项为 `--decoder-batch`。吞吐和播放间隙见[同机复测](rtx3060-render-check.md)。

## 检查与切回默认后端

使用 `curl -f http://127.0.0.1:19383/health` 核对人物后端和源帧数。启动失败时查看 `logs/avatar.log`。已经有对应 Python 环境时，可用 `AVATARRT_AVATAR_PYTHON` 指定其解释器的绝对路径。

要切回 Wav2Lip256，先运行 `repo/scripts/rtx3060 stop`，再运行 `repo/scripts/rtx3060 start`。如需使用原版 96×96 的 Wav2Lip，见[更换模型或服务](module-swaps.md)。
