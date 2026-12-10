# RTX 3060 人物后端

按 [3060 部署指南](rtx3060.md) 建好基础环境，在包含 `repo/`、`models/`、`assets/` 的部署根目录执行。三个模型共用 `assets/portrait.mp4` 和现有的固定音色。默认后端为 Wav2Lip，独立 worker 继续支持 96 和 256 权重。苹果电脑沿用[本机启动命令](local-setup.md)。

```sh
repo/scripts/rtx3060 stop
AVATARRT_AVATAR_BACKEND=musetalk repo/scripts/rtx3060 start
curl --fail http://127.0.0.1:19383/health
# 浏览器完成对话后切回默认模型
repo/scripts/rtx3060 stop
repo/scripts/rtx3060 start
```

可选值为 `wav2lip`、`ditto`、`musetalk`。检查健康响应的 `backend`、`device` 和 `source_frames`。可用 `AVATARRT_AVATAR_PYTHON` 覆盖两个可选模型的解释器。启动失败时，查看部署根目录的 `logs/avatar.log`，修复后用同一命令重试。

## MuseTalk 1.5

```sh
git clone https://github.com/lipku/LiveTalking.git musetalk-src
git -C musetalk-src checkout --detach c7269433a2b6ecebcd9342445d2ecc882c98b0da
python3.12 -m venv musetalk-env
musetalk-env/bin/pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu126
musetalk-env/bin/pip install diffusers==0.43.0 transformers==5.22.2 accelerate==1.15.0 opencv-python-headless==4.10.0.84 aiohttp==3.14.5 soxr==1.1.0 scipy==1.15.0 soundfile
```

在 `musetalk-models/` 下准备以下文件。表中列出实测权重 SHA-256，可用 `sha256sum` 核对。各模型的使用条款见来源页面。

| 子目录 | 文件 | 权重 SHA-256 | 来源 |
| --- | --- | --- | --- |
| musetalkV15 | musetalk.json、unet.pth | `7ebf6c98c181e20838e4c0054e96e944ac60d5d692cc01db42839fe11b787007` | [MuseTalk](https://huggingface.co/TMElyralab/MuseTalk) |
| sd-vae | config.json、diffusion_pytorch_model.safetensors | `a1d993488569e928462932c8c38a0760b874d166399b14414135bd9c42df5815` | [sd-vae-ft-mse](https://huggingface.co/stabilityai/sd-vae-ft-mse) |
| whisper | config.json、preprocessor_config.json、pytorch_model.bin | `9607f98a2b22d9e229ae43c52ecea79dcede9e0c5cfae67e8da6eda86d8aac1d` | [Whisper tiny](https://huggingface.co/openai/whisper-tiny) |

首次启动使用[模型清单](models.md)中的 S3FD，在 CPU 对 25 fps 原片逐帧检测、平滑人脸框，再用 VAE 编码裁切区域。后续从 `cache/musetalk/` 加载。原片、检测器、VAE 配置或权重变化会生成新目录。每批最多四个输出帧，尾批按真实音频长度收尾。

## Ditto

```sh
git clone https://github.com/anthony-rm/livetalking.git ditto-box
git -C ditto-box checkout --detach 856e0c1059e21f381cc788d361c81b9f9970aa5b
git clone https://github.com/antgroup/ditto-talkinghead.git ditto-src
git -C ditto-src checkout --detach c3e47eee2e626500017a0556b470d6d4182f85e8
bash ditto-box/scripts/ditto/apply_upstream_patches.sh --tree "$PWD/ditto-src"
```

在 `ditto-env/` 准备匹配上游的 Python 环境。实测使用 Python 3.12、CUDA 12.6 版 PyTorch 2.9.1、TensorRT 10.13.3.9、onnxruntime-gpu 1.19.2，还需要 aiohttp、soxr 和上游运行依赖。准备以下部署文件：

- `ditto-weights/ditto_cfg/v0.4_hubert_cfg_pytorch.pkl` 必须是本部署的独立可写副本。上游会回写这个文件。
- `ditto-weights/ditto_pytorch/` 保存模型与 aux_models，包括 `hubert_streaming_fix_kv.onnx`。权重及使用条款见 [Ditto 上游](https://github.com/antgroup/ditto-talkinghead)。
- 实测的 512 路径使用 `ditto-weights/warp_hybrid_engines/hyb_seg{A,B,C}.engine` 和 `ditto-weights/warp_b10_engines/decoder_b10_fp16.engine`。TensorRT 引擎须匹配显卡和运行库，导出和构建工具见[固定版本脚本](https://github.com/anthony-rm/livetalking/tree/856e0c1059e21f381cc788d361c81b9f9970aa5b/scripts/ditto)。本次复用了已构建引擎，尚未验证从干净系统构建全部引擎。
- 首次准备将人物写入 `data/avatars/portrait-*/`。用 `AVATARRT_AVATAR_BACKEND=ditto repo/scripts/rtx3060 start` 启动。HuBERT、TensorRT 十帧批和尾帧截取由 Ditto 适配器处理。

## 实机记录

2026-12-10，Edge 通过网页麦克风入口接收相同的三段中文录音。第二轮播报时输入第三段。检查网页转写、第一和第三轮播放确认、插话后旧轮帧和音频调度、待机恢复，以及挂断后重开麦克风。使用 Qwen 对话模型、Qwen TTS 的 Serena 音色和 Wav2Lip256。换模仅替换人物服务。Linux 使用 12 GiB RTX 3060、WSL2 和默认 160 ms 播放配置。Mac 使用 Apple M5、24 GB 统一内存。基线为 `395ada4`。本轮为已有模型环境的功能回归。

| 平台与模型 | 首音 ms | 首个播报画面 ms | 绘制 fps | 播放间隙数 | 插话停音 ms | 峰值显存 MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mac Wav2Lip 基线 | 4230 | 4141 | 23.4 | 0 | 394 | — |
| Mac Wav2Lip 本轮 | 4295 | 4216 | 25.1 | 0 | 410 | — |
| 3060 Wav2Lip 基线 | 2666 | 2277 | 23.2 | 1 | 337 | — |
| 3060 Wav2Lip 基线显存补测 | 3238 | 2994 | 25.0 | 0 | 361 | 7863 |
| 3060 Wav2Lip 本轮 | 3042 | 2802 | 24.9 | 0 | 355 | 7843 |
| 3060 Ditto | 5358 | 5124 | 15.8 | 5 | 346 | 12101 |
| 3060 MuseTalk | 4314 | 3612 | 14.9 | 4 | — | 12061 |

首音和首帧从第一轮提交问句计时，帧率按浏览器第一轮实际绘制时间计算。播放间隙统计相邻 40 ms 音频块的计划起播时间相差超过 80 ms 的次数。停音从第三段录音开始到浏览器停止旧轮播放源。MuseTalk 在 346 ms 检出插话，但此时没有在播音源可供测量。显存是对话期间整卡采样峰值。单次记录的波动不足以判定默认后端延迟发生回归或改善。Ditto 和 MuseTalk 在上述组合下均未达到持续 25 fps。

固定 22,050 Hz PCM 长 2.96 秒。相同人物、起始相位和输入长度下，三个模型均返回 74 帧。与等长静音比较，Wav2Lip、Ditto、MuseTalk 的嘴部区域分别有 73、74、74 帧像素发生变化。该项检验输入能驱动嘴部，不评价主观口型质量。两种新模型在两次连续取消后重新建流，单个 PCM 样本正确产生一帧并结束。人物视频 SHA-256 为 `f490caca4940ff60fd0537296ee1284dde2d3607b79dd9d6cf1b9d87d8ac8653`，固定 PCM 为 `d37b1c021c6de923a327f6cdbcc32b52ece0e6101cf7a335deebf79455291cf1`。

人物库的导入、准备进度、预览与下次通话选择见[网页人物管理设计](avatar-management-design.md)。
