# AvatarRT

AvatarRT 是一个面向实时数字人对话的模块化推理与交互框架。当前版本提供单用户本地浏览器演示：输入文字，浏览器播放合成语音，并按音频能量驱动头像嘴型。点击「打断回答」或发送新问题即可切换轮次。

## 本机运行

使用 Python 3.12。macOS 使用系统中文音色 Tingting；Linux 后端需要支持普通话的 `espeak-ng` 命令。

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m avatarrt
```

打开 <http://127.0.0.1:8765>，输入任意问题，听到回复后点击「打断回答」，再发送第二个问题。默认对话后端返回两段固定文本，便于重复测试。用下列命令在另一个端口启动回声后端，复用同一个页面、语音适配器和人物驱动：

```sh
python -m avatarrt --dialogue echo --port 8766
```

在回声模式下，完整播完两轮即可听到对上一条问题的引用。被打断的回答不会提交到对话历史。

## 持续语音对话

在本机 Edge 打开页面，点击「开启麦克风」并允许访问。说完一句并自然停顿，页面会显示普通话转写并自动提交。播放回答时可以直接开口打断。点击「关闭麦克风」即可释放设备，文字输入仍可用。

先准备 SenseVoice Small INT8 的 `model.int8.onnx` 和 `tokens.txt`，以及 Silero 的 `silero_vad.onnx`，然后指定模型文件路径。麦克风音频在本机内存处理。浏览器请求设备回声消除，并用实际播放信号削弱麦克风中的相关回声。使用 `--dialogue echo` 可以听到对转写内容的复述。[SenseVoice 模型](https://k2-fsa.github.io/sherpa/onnx/sense-voice/pretrained.html) · [Silero VAD 权重](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx)

```sh
python -m pip install -r requirements-voice.txt
python -m avatarrt --asr-model-dir /path/to/sensevoice --vad-model /path/to/silero_vad.onnx
```

## 本机 Qwen3 对话

在 Apple Silicon Mac 上，可用 MLX-LM 运行已下载的 Qwen3-4B-Instruct-2507 4-bit 模型。安装时使用 MLX-LM 0.32.2。将命令中的模型目录替换为实际路径。[MLX-LM 服务文档](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/SERVER.md)

```sh
mlx_lm.server --host 127.0.0.1 --port 19190 --model /path/to/qwen3-4b-4bit
```

在另一个终端启动 AvatarRT。以下配置提供文字和麦克风入口，默认使用 MLX-LM 启动时加载的模型。

```sh
python -m avatarrt --dialogue http --port 8766 \
  --llm-url http://127.0.0.1:19190/v1/chat/completions --llm-model default_model \
  --asr-model-dir /path/to/sensevoice --vad-model /path/to/silero_vad.onnx
```

打开 <http://127.0.0.1:8766> 体验模型对话，或打开 `8765` 上的固定回复演示做对照。对话后端接收当前问题和已播放完的会话历史，最多生成 160 tokens，按可朗读的句段交给 TTS。

## 仓库结构

```text
avatarrt/
  __main__.py       启动与 WebSocket 路由
  session.py        会话、轮次和打断
  voice_input.py    麦克风输入的切段与转写调度
  adapters/
    contracts.py    对话、合成和人物驱动接口
    asr/            语音识别
    vad/            语音活动检测
    dialogue/       对话生成
    tts/            语音合成
    avatar/         人物驱动
  web/              浏览器界面、采音和播放
tests/              回归测试
configs/            预留的配置示例目录
assets/             预留的可公开演示素材目录
docs/               预留的架构与部署文档目录
```

- 对话适配器逐段返回文本，语音适配器产出 22,050 Hz 单声道 16 位小端 PCM，人物驱动为每块音频返回嘴部开合值。本地 TTS 按文本段合成，再分块传输。[模型接口](avatarrt/adapters/contracts.py)
- [会话核心](avatarrt/session.py) 为每个连接维护活动轮次，在取消后拒收迟到的推理结果，并在播放确认后保存最近八轮问答。关闭会话时会主动关闭支持 `aclose()` 的迭代器，最多等待一秒。异步适配器负责响应取消并释放本轮资源。
- 服务入口组装适配器，通过 WebSocket 传递问题、控制指令和媒体。流式对话适配器管理生成请求、句段交付和取消。[服务入口](avatarrt/__main__.py) · [流式对话适配器](avatarrt/adapters/dialogue/http_dialogue.py)
- [浏览器播放](avatarrt/web/app.js) 用 Web Audio 调度 PCM，并按同一播放时钟驱动嘴型。起播和断供后会累计约 160 毫秒音频再播放，收到结束消息后会播放剩余音频。打断时清空缓冲、停止已安排的音源，并按轮次过滤旧消息。

模块装配参考 OpenAvatarChat 的 handler 机制，回复音频同时供播放与人物驱动的路径参考 LiveTalking。AvatarRT 可以独立运行，模型后端由启动参数选择。[OpenAvatarChat](https://github.com/HumanAIGC-Engineering/OpenAvatarChat) · [LiveTalking](https://github.com/lipku/LiveTalking)

## 验证

```sh
python -m unittest discover -s tests -v
```

测试覆盖轮次历史、样本偏移、适配器替换、迟到音频和转写、语音切段、模型请求取消以及断连后的下一轮恢复。演示头像使用能量驱动的简易动画。
