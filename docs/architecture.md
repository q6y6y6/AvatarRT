# 架构与模型接入

## 仓库结构

```text
avatarrt/
  __main__.py       启动与 WebSocket 路由
  session.py        会话、轮次和打断
  voice_input.py    麦克风输入的切段与转写调度
  adapters/
    contracts.py    模型接口和音频格式
    asr/            语音识别
    vad/            语音活动检测
    dialogue/       对话生成
    tts/            语音合成 HTTP 客户端
      qwen/         Qwen TTS 模型和 worker
      vits/         VITS 模型和 worker
    avatar/         人物 HTTP 客户端、句段流和共用画面处理
      sfd/          Wav2Lip 和 MuseTalk 共用的人脸检测
      wav2lip/      Wav2Lip 渲染、音频特征和服务入口
      ditto/        Ditto 渲染和 worker
      musetalk/     MuseTalk 渲染和 worker
  web/              浏览器界面、采音和播放
scripts/            部署及启停命令
tests/              回归测试
assets/             预留的可公开演示素材目录
docs/deployment/    按平台组织的部署指南
docs/               功能用法与模型接入文档
```

人物驱动和语音合成的独立服务在各模型子包中实现。人物服务的入口和渲染实现见[人物驱动源码导读](../avatarrt/adapters/avatar/)。语音合成服务用 `python -m avatarrt.adapters.tts.<模型>.worker` 启动，既有的 `<模型>_worker` 命令继续兼容。

## 会话链路

- ASR 接收完整语段并返回转写，VAD 接收 16 kHz 音频帧并返回说话状态和已完成的语段。启动入口分别装配识别器和 VAD 工厂，每次开启收音时创建独立的 VAD 实例。替换其中一个只需实现对应接口并在启动入口装配。[模型接口](../avatarrt/adapters/contracts.py)
- 对话适配器逐段返回文本，语音适配器产出 22,050 Hz 单声道 16 位小端 PCM。会话按句请求人物画面，把每帧 JPEG 与相同时间段的 PCM 成对交付。
- [会话核心](../avatarrt/session.py) 为每个连接维护活动轮次，在取消后拒收迟到的推理结果，并在播放确认后保存最近八轮问答。关闭会话时会主动关闭支持 `aclose()` 的迭代器，最多等待一秒。异步适配器负责响应取消并释放本轮资源。
- 服务入口组装适配器，通过 WebSocket 传递问题、控制指令和媒体。流式对话适配器管理生成请求、句段交付和取消。[服务入口](../avatarrt/__main__.py) · [流式对话适配器](../avatarrt/adapters/dialogue/http_dialogue.py)
- [浏览器播放](../avatarrt/web/app.js) 用 Web Audio 调度 PCM，并按同一播放时钟绘制对应画面。通用启动默认积累 320 毫秒（3060 部署脚本选择 160 毫秒）已解码的音画再起播。浏览器可用 `buffer_ms` 选择 80、160 或 320 毫秒。同一轮断供后，浏览器优先积累双倍缓冲，最多 320 毫秒。从已安排音频的末尾算起，若等待时间已达到该目标且已解码音画达到初始缓冲量，就用现有音画恢复播放。轮次结束或打断时恢复初值，轮末剩余的短音频可以播完。音频输出推进时浏览器回报播放位置，后台标签页暂停绘制时也能继续播报，会话最多预送一秒音画。待机时浏览器缓存原片帧，按 25 fps 正放、倒放，等待回复时继续循环。首个说话帧根据待机位置和已用生成时间估算。浏览器用约 100 毫秒淡化切换时的姿态差异。播毕或打断后从实际显示的位置继续待机，打断时立即停止旧音并清空旧轮缓冲。

## 人物驱动服务接口

内置人物服务随 AvatarRT 分发。部署时安装所选后端的软件包，并准备对应权重和人物视频。 [人物后端](avatar-backends.md)

替换人物驱动模型时，在新服务中实现以下接口，并通过 `--avatar-url` 配置服务地址。

- `GET /idle.jpg?frame=N` 返回原片第 N 帧的 JPEG，默认第 0 帧。响应头 `X-Avatar-Frames` 和 `X-Avatar-Fps` 分别给出原片帧数和帧率（25 fps）。只提供单张待机图的服务仍可使用。
- `POST /render?start_frame=0` 以 `application/octet-stream` 接收单声道 22,050 Hz PCM16LE。以 `application/x-ndjson` 返回 `{"type":"frame","index":0,"jpeg":"..."}`，其中 JPEG 为 Base64，每个句段的索引从零开始。每 40 毫秒音频对应一帧，末尾不足 40 毫秒也返回一帧。成功时以 `{"type":"done","frames":1}` 结束，`frames` 为本次帧数。

### 流式人物驱动

启动时指定 `--avatar-input stream` 可使用人物服务的 `/render-stream?start_frame=N`。每句建立一条 WebSocket 连接。客户端先送一个二进制 PCM16LE 块（22,050 Hz、单声道、最多四个视频帧时长）。服务按顺序返回零至多个二进制画面，每个画面以四字节无符号大端序索引开头，随后是 JPEG。在 `stream` 模式下收到文本 `ready` 后发送下一块。实验性 `--avatar-input pipeline` 使下一块可以与当前渲染重叠，服务仍须按输入顺序返回画面与 `ready`。句末客户端发送 `end`，服务交付剩余画面并返回 `done`。取消直接关闭连接，丢弃未播放的数据。整句服务继续使用默认的 `--avatar-input phrase`。

输入块可以落在任意完整 PCM 样本处。Wav2Lip 在每句内保持重采样状态，在同一个 16 kHz 时间轴上计算包含前后文的梅尔频谱。足够生成一批画面时立即返回，只在句尾补齐模型所需的前瞻。每个视频帧与原始 PCM 的 882 个样本配对，不足一帧的尾部按实际样本数播放。

## 对话与语音合成服务

对话服务使用聊天补全接口，接收当前问题和已经播完的问答历史，返回 SSE 增量文本。AvatarRT 按可朗读的句段请求合成服务。通过 `--llm-url` 和 `--tts-url` 配置服务地址。 [对话客户端](../avatarrt/adapters/dialogue/http_dialogue.py) · [合成客户端](../avatarrt/adapters/tts/http_speech.py)

### 流式语音合成

`--tts-format wav` 保留整句 WAV 接口。`--tts-format pcm` 在同一合成地址请求 `"stream": true` 和 `"response_format": "pcm"`。服务以 `application/octet-stream` 返回连续的单声道有符号 PCM16LE，并在 `X-PCM-Rate` 响应头中给出原采样率。HTTP 块边界可以落在样本中间。适配器拼齐样本并连续重采样到 22,050 Hz，仅在正常结束时排空转换器。中途断连或奇数字节结尾会使本轮失败。只返回 WAV 的服务不需要修改。

## 验证

```sh
python -m unittest discover -s tests -v
node --test tests/*.mjs
```

测试覆盖轮次历史、样本偏移、适配器替换、迟到媒体和转写、语音切段、音频重采样、人物帧顺序、请求取消及错误后的下一轮恢复。
