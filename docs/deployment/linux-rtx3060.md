# 在 Linux RTX 3060 上部署

本指南适用于一台带 12 GiB RTX 3060 的 Linux x86_64 主机。模型在主机上运行，用户通过浏览器采集语音并播放音画。需要兼容 CUDA 12.6 的驱动、Git、Python 3.12（含 venv）、用户级 systemd、`flock`、`ss` 和 `curl`。WSL2 用户需要启用 systemd，可用 `systemctl --user show-environment` 确认。

## 安装环境

在新的工作目录中克隆仓库并安装依赖。

```sh
git clone https://github.com/q6y6y6/AvatarRT.git repo
python3.12 -m venv env
python3.12 -m venv tts-env
for py in env/bin/python tts-env/bin/python; do
  "$py" -m pip install torch==2.9.1 torchvision==0.24.1 torchaudio==2.9.1 \
    --index-url https://download.pytorch.org/whl/cu126
done
env/bin/python -m pip install -r repo/requirements.txt 'transformers==5.22.2' \
  accelerate 'librosa==0.10.2.post1' opencv-python-headless tqdm
tts-env/bin/python -m pip install 'faster-qwen3-tts==0.2.6' 'qwen-tts==0.1.1' aiohttp
env/bin/python -c 'import torch; assert torch.cuda.is_available()'
tts-env/bin/python -c 'from faster_qwen3_tts import FasterQwen3TTS'
```

按[模型与人物素材清单](../models.md)在工作目录准备 `models/` 和 `assets/portrait.mp4`。默认使用 Qwen3、Qwen3-TTS 和 Wav2Lip256，替换人物驱动见[人物后端](../avatar-backends.md)。

<details>
<summary>使用已有的离线环境和安装包</summary>

如果已有包含上述 CUDA 和基础依赖的 Conda 环境，并已将离线安装包放到 `wheels/`，可按以下步骤创建环境。离线布局使用 `env/` 和 `tts-packages/`。启动脚本在存在 `tts-env/` 时优先使用该环境。

```sh
conda create --offline --copy --clone /path/to/prepared-cuda-env -p "$PWD/env"
env/bin/python -m pip install --no-index --find-links ./wheels -r repo/requirements.txt
env/bin/python -m pip install --no-index --find-links ./wheels --no-deps \
  --target ./tts-packages --no-build-isolation faster-qwen3-tts==0.2.6 qwen-tts==0.1.1 \
  transformers==4.57.3 accelerate==1.12.0 huggingface-hub==0.36.0 tokenizers==0.22.1 sox==1.5.0
```

</details>

## 启动与访问

```sh
repo/scripts/rtx3060 start
repo/scripts/rtx3060 status
```

脚本依次启动对话、合成、人物和网页四个服务。状态为 `ready` 时对应服务可以使用，`not-ready` 表示进程正在运行但就绪检查未通过。首次启动需要加载模型并准备人物。GPU 已被其他进程占用、端口冲突或准备文件缺失时，脚本会报出原因。服务日志在工作目录的 `logs/`。

在浏览器所在的电脑运行以下命令，把 `your-ssh-host` 换成部署主机。使用部署主机上的浏览器时可直接访问，无需转发。

```sh
ssh -NT -o ExitOnForwardFailure=yes \
  -L 127.0.0.1:19380:127.0.0.1:19380 your-ssh-host
```

打开 [AvatarRT](http://127.0.0.1:19380/)，开启麦克风。先问一句，再在数字人播报时问第二句，核对转写、口型和旧回答是否停止。结束后运行 `repo/scripts/rtx3060 stop`。重新加载模型或切换配置时，先停止服务，再启动。

## 调整播放配置

默认使用 `AVATARRT_PLAYBACK_PROFILE=stable`，音画播放缓冲为 160 毫秒。要恢复通用设置，停止服务后按以下命令重启。

```sh
AVATARRT_PLAYBACK_PROFILE=compatible repo/scripts/rtx3060 start
```

脚本默认启用流式人物驱动和 PCM 合成。需要接入整句模式时，可设置 `AVATARRT_AVATAR_INPUT=phrase` 和 `AVATARRT_TTS_FORMAT=wav`。已有的 `AVATARRT_LATENCY_TRIAL` 在未指定新配置时仍可用，`1` 对应 `stable`，`0` 对应 `compatible`。
