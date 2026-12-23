# 在 Linux RTX 3060 上部署

这套配置在 Linux x86_64 或启用了 systemd 的 WSL2 上运行。模型和人物素材留在服务器，浏览器负责收音和播放。默认用 SenseVoice、Silero VAD、Qwen3、Qwen3-TTS 和 Wav2Lip256，按单人实时通话配置。服务只在本机监听，HTTPS 子路径部署见[网关运维](../operations.md)。

推荐 Ubuntu 22.04 或 24.04，预编译 CUDA 依赖要求 glibc 2.28 或更新版本。需要 12 GiB RTX 3060、兼容 CUDA 12.6 的驱动、Git、带 venv 的 Python 3.12 和用户级 systemd。启动脚本使用 Bash、系统 `python3`（3.10 以上）、`systemctl`、`systemd-run`、`ss`、`curl` 和 `nvidia-smi`。可先执行 `systemctl --user show-environment >/dev/null` 检查用户服务是否可用。

## 安装

在一个空工作目录准备源码。已拿到 ZIP 时，将解压后的源码目录命名为 `repo/`，跳过 `git clone`，继续执行其余两条命令。模型、素材和 Python 环境放在它的上一级。

```sh
git clone https://github.com/q6y6y6/AvatarRT.git repo
mkdir -p models assets
chmod u+x repo/scripts/rtx3060
```

按[模型清单](../models.md)手动准备 `models/wav2lip256.pth` 和 `assets/portrait.mp4`。先核对权重的使用条件，选择有权使用的 25 fps 单人正脸视频。接下来在工作目录中执行以下两条命令。第一条只打印计划，第二条会创建环境，联网安装依赖并补齐其余模型。大文件复制与校验可能明显影响同机通话，请在停服时进行。

```sh
python3.12 repo/scripts/setup_3060.py --plan --fetch-models
python3.12 repo/scripts/setup_3060.py --fetch-models
```

- 默认使用 Qwen3-TTS。主环境 `env/` 使用 Transformers 5，语音合成的 `tts-env/` 使用 Transformers 4，避免版本冲突。若使用 [CPU 中文合成](#可选的-cpu-中文合成)，两条命令均加 `--tts vits`，可省去 `tts-env/` 和 Qwen3-TTS 权重。
- 需要 [VP8 视频](../protocol.md#可选的-vp8-编码)时加 `--vp8`，启动前设置 `AVATARRT_VIDEO_CODEC=vp8`。该依赖也可用于核对剪辑过的 MP4 在播放器中的实际帧数。
- 不加 `--fetch-models` 时只安装 Python 依赖。安装脚本忽略机器上的 pip 配置文件和 `PIP_*` 环境变量。已有完整离线安装包可用 `--wheelhouse ./wheels`，其中还需包含与脚本匹配的 CUDA 12.6 版 PyTorch 和全部依赖。`--fetch-models` 独立控制模型下载。
- 安装中断后可以重试。脚本会复用自己创建的环境，遇到其他已有环境会退出。已有部署可以运行 `env/bin/python repo/scripts/prepare_models.py check` 核对参考模型，再做预检。其他人物后端见[选择人物驱动](../avatar-backends.md)。

<details>
<summary>已有离线 CUDA 环境和安装包</summary>

从备好的 Conda 环境复制创建 `env/`。以下命令假定 `wheels/` 中已有对应版本的离线安装包和依赖。保留启动脚本兼容的 `tts-packages/` 布局。有 `tts-env/` 时优先使用该环境，损坏的解释器会报错。

```sh
conda create --offline --copy --clone /path/to/prepared-cuda-env -p "$PWD/env"
env/bin/python -m pip install --no-index --find-links ./wheels -r repo/requirements.txt 'transformers==5.22.2'
env/bin/python -m pip install --no-index --find-links ./wheels --no-deps \
  --target ./tts-packages --no-build-isolation faster-qwen3-tts==0.2.6 qwen-tts==0.1.1 \
  transformers==4.57.3 accelerate==1.12.0 huggingface-hub==0.36.0 'tokenizers>=0.22,<0.23' sox==1.5.0
```

</details>

### 可选的 CPU 中文合成

[VITS AISHELL-3](https://k2-fsa.github.io/sherpa/onnx/tts/pretrained_models/vits.html) 支持 0–173 号中文音色，原始采样率为 8 kHz，整句合成，适合显存紧张或更看重短句响应的场景。首次安装时，用以下命令代替上方的默认安装命令。若已有主环境，只需运行 `env/bin/python repo/scripts/prepare_models.py fetch --tts vits`。

```sh
python3.12 repo/scripts/setup_3060.py --tts vits --fetch-models
```

在后续预检和启动所用的终端设置音色，或将变量写入[配置文件](#使用配置文件)。

```sh
export AVATARRT_TTS_BACKEND=vits
export AVATARRT_TTS_SPEAKERS=0,80
```

上面用 66 号默认音色，另提供 0 和 80。若已经启动服务，请先用原配置停止。不要同时指定 Qwen 的音色名或 `pcm` 格式。

## 检查和启动

```sh
repo/scripts/rtx3060 doctor
repo/scripts/rtx3060 start
repo/scripts/rtx3060 status
```

`doctor` 只读检查所选后端的 Python 模块、模型文件和分片、预设音色、GPU 占用、端口以及现有服务的归属和就绪状态。启用 VP8 时还会用网关的 Python 环境检查 MJPEG 解码器和 libvpx 编码器。首次运行时四项均显示“未启动，端口空闲”是正常结果。启动前还会用所选人物后端的 Python 环境检查初始视频能否读取首帧、帧率是否为 25 fps，以及能否生成 JPEG 预览。预检不加载权重，不逐帧查验视频与人脸，也不校验每个包的版本。

`start` 自动执行同一预检，再依次启动对话、合成、人物和网页服务。首次准备人物、模型预热和图捕获需要时间。脚本为每项服务最多等待约 240 秒。用 `status` 确认四项均显示 `ready`。启动失败时脚本只回滚本次新建且仍归本次启动所有的服务。重复执行相同的启动命令会复用已就绪的服务。

| 服务 | 默认端口 | 检查方法 |
| --- | ---: | --- |
| web | 19380 | `GET /health` 检查进程存活，`GET /ready` 汇总三个上游的状态 |
| dialogue | 19381 | `GET /health` 显示模型与设备 |
| speech | 19382 | `GET /health` 显示音色与设备 |
| avatar | 19383 | `GET /health` 显示后端、帧率和源帧数 |

## 第一次通话

四个服务均监听 `127.0.0.1`。在运行浏览器的电脑执行下方命令，将 `your-ssh-host` 换成服务器别名。浏览器就在服务器上时可跳过转发。

```sh
ssh -NT -o ExitOnForwardFailure=yes \
  -L 127.0.0.1:19380:127.0.0.1:19380 your-ssh-host
```

打开 [AvatarRT](http://127.0.0.1:19380/)，点击“开启麦克风”并允许浏览器收音。看到“正在监听”后说一句话，确认能看到转写、听到回答、看到同步口型。播报中再问第二句，确认旧回答及时停止，第二轮正常接上。结束使用后在服务器执行 `repo/scripts/rtx3060 stop`。更改配置和升级代码前也请先停服。

## 选择运行模式

不设任何变量时，Wav2Lip256 使用 `realtime`，MuseTalk、Ditto 和 LiveTalking 使用 `stable`。设置 `AVATARRT_PLAYBACK_PROFILE` 可覆盖默认值。

| 模式 | 网关 | 对话与 Wav2Lip256 |
| --- | --- | --- |
| `realtime` | 160 ms 播放缓冲、150 ms 起音检测、提前分句。单会话允许提前识别，流式 PCM 可缩短首句前导静音 | Qwen3 启用 `--cuda-graph`。Wav2Lip256 用 FP16，流式首批 4 帧，后续批次可先发已完成分析的 3 帧 |
| `stable` | 160 ms 缓冲、150 ms 起音检测、提前分句。关闭提前识别和静音裁剪 | 常规生成，FP32，流式首批 2 帧 |
| `compatible` | 320 ms 缓冲、200 ms 起音检测，沿用通用分句策略 | 常规生成，FP32，流式首批 4 帧 |

- LiveTalking 的 `stable` 和 `realtime` 均使用 480 ms 起播缓冲，跨过首批 400 ms 的音画。其余后端沿用上表。参见[运行环境、人物素材与实测](../livetalking.md)。
- `--early-asr` 只在单会话 SenseVoice 与 Silero 组合中启用，仍等待完整句尾。网页的[设备与播放](../studio.md)可单独调整每次开麦的句尾等待时间。`--trim-opening` 仅裁剪首句已确认的前导静音，最多 120 ms。
- 标准全注意力 Qwen3 的输入与最大生成长度合计不超过 1024 个 token 时可复用解码图，较长上下文走常规生成。图捕获或半精度不适配时，停服并改用 `stable`。
- 仅在未设置运行模式时读取旧变量 `AVATARRT_LATENCY_TRIAL`，1 对应 `stable`，0 对应 `compatible`。

## 使用配置文件

可复制 [rtx3060.env 模板](../../examples/rtx3060.env) 再按本机端口与音色调整。另起实例时，在工作目录创建 `studio.env`，为它选择唯一实例名和四个连续空闲端口。以下示例保留默认音色 Serena，另提供 Vivian 和 Uncle_Fu。

```dotenv
AVATARRT_INSTANCE=studio
AVATARRT_BASE_PORT=20380
AVATARRT_PLAYBACK_PROFILE=realtime
AVATARRT_MAX_SESSIONS=1
AVATARRT_TTS_VOICE=Serena
AVATARRT_TTS_SPEAKERS=Vivian,Uncle_Fu
```

```sh
repo/scripts/rtx3060 --env-file studio.env doctor
repo/scripts/rtx3060 --env-file studio.env start
repo/scripts/rtx3060 --env-file studio.env status
```

SSH 转发中的远端端口改成 20380。停止此实例时运行 `repo/scripts/rtx3060 --env-file studio.env stop`。只读取显式指定的配置文件，每行一项，也可写空行或整行 `#` 注释。值按字面读取，无需引号或 `export`，不执行 Shell 表达式。环境变量优先。旧版脚本已有的变量留空时按默认值处理，音色列表 `AVATARRT_TTS_SPEAKERS=` 留空则只开放默认音色。

| 变量 | 默认值与作用 |
| --- | --- |
| `AVATARRT_INSTANCE` | 默认留空。命名实例使用 1–32 位小写字母、数字或连字符，首位不能是连字符 |
| `AVATARRT_BASE_PORT` | 默认 19380，允许 1–65532，依次分配网页、对话、合成、人物端口 |
| `AVATARRT_MAX_SESSIONS` | 默认 1，可设 1–32。限制接入数，实际并发能力需压测 |
| `AVATARRT_TTS_BACKEND` | 默认 `qwen`，可选 `vits` 或 [`indextts` 个性化音色](../indextts.md) |
| `AVATARRT_TTS_VOICE` | Qwen 默认 `Serena`，VITS 默认 `66`，IndexTTS 固定 `SSB0005_v1`。可用音色见本地 Qwen3-TTS 配置的 `talker_config.spk_id` |
| `AVATARRT_TTS_SPEAKERS` | 省略时 Qwen 另提供已有的中文预设，VITS 只开放默认音色。逗号分隔额外音色，如 `Vivian,Uncle_Fu`。显式写空值仅保留默认音色 |
| `AVATARRT_SYSTEM_PROMPT_FILE` | 可选 UTF-8 角色提示文件，1–4096 个字符。相对路径以 `repo/` 的上级工作目录为准。修改内容后重启 |
| `AVATARRT_LIBRARY` | 默认 1。设为 0 关闭网关人物管理 API 与网页入口，保留通话 |
| `AVATARRT_PUBLIC_ORIGIN` | 默认核对当前来源。外部 HTTPS 站点填写完整来源，如 `https://avatar.example.org`，配置见[反向代理示例](../operations.md) |
| `AVATARRT_TTS_FORMAT`、`AVATARRT_AVATAR_INPUT` | Qwen 默认 `pcm`，VITS 和 IndexTTS 只支持 `wav`。人物默认 `stream`。整句接口分别选 `wav` 和 `phrase`，实验性流式接口可选 `pipeline` |
| `AVATARRT_VIDEO_CODEC` | 默认 `jpeg`。跨网段可选 `vp8`，需在主环境安装 [视频编码依赖](../protocol.md#可选的-vp8-编码) |
| `AVATARRT_LIVETALKING_AVATAR` | LiveTalking 表情素材目录名，默认 `morph_sfhq01f`。使用此后端时关闭视频人物库 |
| `AVATARRT_AVATAR_BACKEND` | 默认 `wav2lip`。另支持 `musetalk`、`ditto` 和 `livetalking`。专用解释器 `AVATARRT_AVATAR_PYTHON` 只能通过环境变量指定绝对路径 |
| `AVATARRT_DITTO_DECODER_BATCH` | 默认 10，另可选 1 或 5，需与已构建的[解码引擎](../avatar-backends.md)一致 |
| `AVATARRT_SHARE_GPU` | 默认 0，预检和每项服务启动前检查其他 GPU 计算进程。确认允许共享且显存充足后才设为 1，端口和归属检查仍有效 |

命名实例的日志、缓存、人物库和临时文件位于 `instances/studio/`，共用工作目录的解释器、初始视频和模型权重。Ditto 链接共用的 `ditto-weights/`，人物缓存写到本实例 `data/avatars/`。MuseTalk TensorRT 引擎放入本实例 `cache/musetalk/engines/`。

## 中文音色与合成保护

Qwen 合成服务固定使用中文。按[模型卡的音色表](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice#supported-speakers)，默认提供 Serena、Vivian、Uncle_Fu、Dylan（北京）和 Eric（四川）。若需要跨语言音色，可显式设置默认音色或额外列表。请先试听实际业务短句，跨语言合成可能出现误读或长时间停顿。

本地 Qwen 合成按句长限制持续时间，防止模型迟迟没有生成结束标记而阻塞下一位用户。上限为 2 秒加每个字符 560 ms，最短给 4.4 秒，最长 60 秒。超过上限后 WAV 返回 502，流式 PCM 中断，本轮不会进入已播完的历史。合成日志 `speech.log` 中的 `Qwen3-TTS speech duration limit exceeded` 只记录时限，可用它区分超长保护和其他连接中断。下一次开口可以继续对话。频繁触发时先试用 Serena，并检查上游输出是否适合朗读。

## 排查启动失败

- **GPU 被占用**时先查看 `nvidia-smi`。多实例会分别加载模型，12 GiB 显存可能无法容纳两套服务。共享开关不预留显存。
- **端口冲突或服务不属于当前工作区**时，更换实例名与起始端口。请从原工作区管理已运行的服务。
- **状态为 `not-ready`** 时先在服务器运行 `curl -sS http://127.0.0.1:19380/ready`，查找失败的上游。默认日志在 `logs/`，例如 `tail -n 60 logs/avatar.log`。命名实例需替换端口和日志目录。
- **找不到用户总线**时，先确认当前登录用户可执行 `systemctl --user show-environment >/dev/null`。WSL2 需启用 systemd。
