# 模块替换验证

本次验证从 `608feae` 开始，依次替换语音合成、识别、活动检测、对话与人物驱动。每次只改一类模块的启动参数，重新建立会话，使用同一组录音，随后恢复基线。会话、网页、传输协议和人物素材保持不变。

## 复现环境

先按[本机部署](local-setup.md)启动 Qwen3、Qwen3-TTS 和 Wav2Lip256。使用同一段 25 fps 单人视频启动两个人物服务，将权重、视频与测试录音保存在仓库外。以下命令从仓库根目录运行。将路径换成本机实际值。模型服务各用一个终端，框架用同一个终端依次重启。

```sh
MODELS=/path/to/replacement-models
SENSEVOICE=/path/to/sensevoice
SILERO=/path/to/silero_vad.onnx
QWEN_TTS=/path/to/qwen3-tts
start_app() {
  .venv/bin/python -m avatarrt --port 8768 \
    --tts-url "http://127.0.0.1:${TTS_PORT:-19183}/v1/audio/speech" \
    --tts-model "${TTS_MODEL:-$QWEN_TTS}" --tts-voice "${VOICE:-Serena}" \
    --asr "${ASR:-sensevoice}" --asr-model-dir "${ASR_DIR:-$SENSEVOICE}" \
    --vad "${VAD:-silero}" --vad-model "${VAD_PATH:-$SILERO}" \
    --llm-url "http://127.0.0.1:${LLM_PORT:-19190}/v1/chat/completions" \
    --avatar-url "http://127.0.0.1:${AVATAR_PORT:-19184}"
}
start_app
```

用 Edge 打开 <http://127.0.0.1:8768/>。每组先停止框架，再用下列对应命令启动。复测后按 Ctrl+C，执行不带覆盖参数的 `start_app`，刷新页面并重放三段录音。

| 模块 | 替换后的框架启动命令 | 变化的位置 |
| --- | --- | --- |
| 合成 | `TTS_PORT=19185 TTS_MODEL=vits-icefall-zh-aishell3 VOICE=66 start_app` | WAV 服务、模型和音色 |
| 识别 | `ASR=paraformer ASR_DIR="$MODELS/sherpa-onnx-paraformer-zh-small-2024-03-09" start_app` | CPU 识别器和对应权重 |
| 活动检测 | `VAD=ten VAD_PATH="$MODELS/ten-vad.onnx" start_app` | VAD 类型和权重。16 kHz 的每个 512 样本输入帧由 TEN 分两窗处理 |
| 对话 | `LLM_PORT=19191 start_app` | SSE 对话服务地址。两个端点分别加载单一模型 |
| 人物 | `AVATAR_PORT=19186 start_app` | 人物服务地址。新实例使用 96×96 人脸输入和对应权重 |

### 启动第二套服务

VITS 使用框架已有的 sherpa-onnx 2.0.1。解压模型包并保留字典和 FST 文件。音色 66 的输出由现有 HTTP 适配器重采样。浏览器打断后，可在 sherpa 的下一个生成回调停止后续计算，已经开始的原生计算块仍可能运行至回调边界。

```sh
.venv/bin/python -m avatarrt.adapters.tts.vits.worker \
  --model-dir /path/to/replacement-models/vits-icefall-zh-aishell3 --port 19185
```

Paraformer 和 TEN 由框架直接加载，无须独立服务。Paraformer 使用包内的 `model.int8.onnx` 和 `tokens.txt`。对话服务在 MLX-LM 环境中启动，访问各自的 `/v1/models` 可核对实际加载路径。

```sh
mlx_lm.server --host 127.0.0.1 --port 19191 --model /path/to/replacement-models/qwen25
```

原版 Wav2Lip 和 256 版共用人脸检测、梅尔频谱、帧合成和 HTTP 协议。原版从独立源码加载 96×96 网络，用官方 SD-NOGAN 权重严格匹配网络参数。请只加载可信上游提供的 TorchScript 文件。两个服务均可从 `/health` 查看 `face_size` 和 `device`。原版优先使用 MPS，可退回 CPU。本轮指标按实际运行设备记录。

```sh
git clone https://github.com/Rudrabha/Wav2Lip /path/to/replacement-models/Wav2Lip
git -C /path/to/replacement-models/Wav2Lip checkout bac9a81e63ecc153202353372e5724b83d9e6322
../avatarrt-avatar-venv/bin/python -m avatarrt.adapters.avatar.wav2lip.worker \
  --port 19186 --original-root /path/to/replacement-models/Wav2Lip \
  --video /path/to/same-portrait.mp4 --engine-root /path/to/model-source \
  --weights /path/to/replacement-models/Wav2Lip-SD-NOGAN.pt \
  --detector-weights /path/to/same-s3fd.pth
```

### 模型来源与文件校验

在各自文件上运行 `shasum -a 256 文件名`。表中为此次下载的实测 SHA-256，可用来识别相同文件。人物模型的适用范围见[上游使用条款](https://github.com/Rudrabha/Wav2Lip#license-and-citation)。

| 替代模型与来源 | 校验对象 | SHA-256 |
| --- | --- | --- |
| [VITS AISHELL-3](https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-icefall-zh-aishell3.tar.bz2) | `vits-icefall-zh-aishell3.tar.bz2` | `ab468db3a3308cdd861495e0db2f25d79418a0c00639f74944c7cdf5dd8c6ec1` |
| [Paraformer 中文小模型](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-paraformer-zh-small-2024-03-09.tar.bz2) | `sherpa-onnx-paraformer-zh-small-2024-03-09.tar.bz2` | `da92b3db5218c5be53aad53e57d1b6e63e7fc98a0e054fbdd6dbe18e9c6b1450` |
| [TEN VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx) | `ten-vad.onnx` | `718cb7eef47e3cf5ddbe7e967a7503f46b8b469c0706872f494dfa921b486206` |
| [Qwen2.5-1.5B-Instruct 4-bit](https://huggingface.co/mlx-community/Qwen2.5-1.5B-Instruct-4bit/tree/8b403126fc14f14cfc99bb4cfa72ecbc129ea677) | `model.safetensors` | `0979f33d1bc58afcf696d13f57977644e7b11a6f0eec3e631d8e9463d18c0717` |
| [原版 Wav2Lip 权重](https://github.com/Rudrabha/Wav2Lip/tree/bac9a81e63ecc153202353372e5724b83d9e6322#getting-the-weights) | `Wav2Lip-SD-NOGAN.pt` | `7ab9249147fd8d7884983567883222b7a86b6f94282354887825dfee7d608999` |

## 验收方法

1. 在同一浏览器通过麦克风输入依次重放「请问 3 加 5 等于多少」「请用三句话介绍怎样养成阅读习惯」「请问 9 加 4 等于多少」。第一轮播完再开始第二轮，第三段在第二轮正在播放时注入。三段应各转写一次，第一和第三轮应回答 8、13 并播毕。检查第二轮被取消、旧音画停止、待机恢复且历史顺序正确。
2. 另外用同一句「你好，今天一起测试数字人的声音」请求两种合成服务，比较 WAV 源样本数与重采样后的时长。给每个 VAD 输入纯静音，再输入两段以 1.5 秒静音隔开的算术题。检查开口次数、完成段数和数字。给两种对话模型分别说「请记住，我的名字是小林」，播毕后问名字。用同一段 PCM 和等长全静音从原片相同相位驱动两个模型，比较同一模型在两种音频下生成的下半脸，排除原片自身运动。
3. 首音从浏览器发送已转写的问题（`ask`）计至 Web Audio 输出时钟估算的第一个样本。打断从第三段录音开始注入计至浏览器调用旧音源的停止方法。若打断到达时旧音频队列已经播空，则分别记录最后一块旧音频的结束时间和收到打断事件的时间。两种情况均检查打断后旧轮没有继续播放或绘制。记录浏览器的音画调度、播放回执和画布切换。这个口径不含用户说完至识别完成的等待，也没有测量扬声器的物理声压。

## 本机实测

2026-12-09，Apple M5、24 GB 内存、macOS 27.2.1、Microsoft Edge 158.0.4370.61。MLX-LM 0.32.2、MLX Audio 0.6.4、sherpa-onnx 2.0.1。使用无头 Edge，将固定录音注入浏览器麦克风输入流，经过页面的采音处理、WebSocket、模型服务和浏览器播放。播放端静音。本次没有把主观音质、物理麦克风回采或音箱延迟纳入验收。

初始提交的三段录音分别在提交问题后的 4,682、3,269、1,736 ms 起播。播放中插话后 410 ms 停止旧音源，两道题分别回答 8 和 13。下表按同一模型组合内的三轮顺序记录首音。每个数值是一次运行的观测，包含模型加载状态及当时的系统负载。

| 模块与替代实现 | 替换后三轮首音（ms） | 替换后停音（ms） | 切回后三轮首音（ms） | 切回后停音（ms） | 结论 |
| --- | --- | ---: | --- | ---: | --- |
| 语音合成 · VITS | 952 / 933 / 682 | 409 | 1480 / 2725 / 1355 | 406 | 通过 |
| 语音识别 · Paraformer | 1606 / 3055 / 1519 | 407 | 1787 / 2733 / 1557 | 420 | 通过 |
| 活动检测 · TEN | 1826 / 2690 / 1540 | 281 | 1398 / 2692 / 1556 | 419 | 通过 |
| 对话 · Qwen2.5 | 4404 / 2916 / 1675 | 397 | 1713 / 2698 / 1827 | 403 | 通过 |
| 人物驱动 · Wav2Lip 96 | 1000 / 2758 / 1197 | 405 | 1943 / 4224 / 1463 | 391 | 通过 |

十次三轮回放均得到 8 和 13，第二轮被打断，第三轮播毕。对话记录中每段录音只出现一次。浏览器回到了待机画面，打断后没有继续调度旧轮声音，也未观察到旧轮说话画面再次出现。首音数据用于复现此次运行，不代表性能分布。

### 单项核对

- **语音合成**　相同短句首次测得 Serena 返回 24,000 Hz、65,280 个样本，重采样得到 59,976 个样本，均为 2.720 秒。VITS 音色 66 返回 8,000 Hz、21,624 个样本，重采样得到 59,601 个样本，前后为 2.703000 和 2.702993 秒。
- **语音识别**　固定 Silero，SenseVoice 转写「请问3加5等于多少？」「请问9加4等于多少？」。Paraformer 转写「请问三加五等于多少」「请问九加四等于多少」。两者都保留了运算和数字，标点与数字书写形式不同。
- **活动检测**　1.5 秒纯静音在两种检测器中都未触发。用同样的静音隔开两段录音，两者都检测到两次开口，各提交两段。Silero 两段分别为 33,312 和 33,824 个 16 kHz 样本，TEN 为 33,056 和 34,080 个样本，交给 SenseVoice 后得到相同的两道题。
- **对话**　两个 MLX-LM 端点列出的权重路径分别对应 Qwen3-4B 和 Qwen2.5-1.5B。两者都以 SSE 返回回复，在完成「记住我的名字」这轮播放后，均回答「你的名字是小林」。
- **人物驱动**　使用同一段 26 帧原片、相同起始相位和同一段 2.720 秒 PCM。两个 MPS 服务均返回 68 帧，按 25 fps 播放亦为 2.720 秒。两次测量中，256 版请求分别耗时 4.445 和 2.447 秒，96 版为 1.524 和 0.760 秒（包括本机 HTTP 和解码）。对等长静音重复渲染，在检测人脸的嘴部区域比较灰度，差值超过 10 且变化超过 30 个像素的帧分别为 65/68 和 64/68。该测量能区分音频驱动的嘴部变化和原片本身的运动。没有给唇读准确率或视觉质量打分。

### 回归与限制

在框架虚拟环境中运行 `python -m unittest discover -s tests -v` 和 `node --test tests/*.mjs`。原有 31 项和新增 5 项共 36 项通过。新增测试覆盖识别器装配、两种 VAD 的输入窗口和段落交付、VITS 的音色与 WAV、无效请求以及断开后停止生成。

早期回放中，部分旧轮在收到插话事件前短暂播空。最终回放在第二轮画布开始展示说话帧后注入第三段，并同时记录旧音源停止及后续调度，避免把播放欠载当作主动停音。首音和停止时间只代表本机本次回放。人物组仅验证 Wav2Lip 系列的两种网络实现。跨架构人物驱动、RTX 3060 部署与 LiveTalking 同机性能对照均未在此次测试中执行。
