# 架构与模型接入

网关在一个进程内负责收音、检测、识别与会话。三个独立推理服务用 HTTP 或 WebSocket 连接，允许各模型使用不同的 Python 环境。浏览器使用原生 JavaScript，无需前端构建。

```mermaid
flowchart LR
    B[浏览器] -->|16 kHz 语音| V[网关 · VAD 与 ASR]
    V -->|转写编号| B
    B -->|确认本次转写| S[会话]
    S -->|最近八轮与本次转写| D[对话服务]
    D -->|SSE 句段| S
    S -->|句段和音色| T[合成服务]
    T -->|PCM 或 WAV| S
    S -->|22.05 kHz PCM| A[人物驱动]
    A -->|25 fps JPEG| S
    S -->|PCM 配 JPEG 或 VP8| B
    B -->|播放进度与打断| S
```

## 从哪里改

| 目标 | 入口 |
| --- | --- |
| 启动、参数、服务地址与凭据 | [命令入口](../avatarrt/__main__.py) · [配置校验](../avatarrt/settings.py) · [RTX 启动器](../scripts/rtx3060.py) |
| HTTP、WebSocket 和运行状态 | [路由与连接生命周期](../avatarrt/gateway.py) · [命令分发](../avatarrt/protocol.py) · [指标](../avatarrt/metrics.py) |
| 语音与中断 | [收音与转写](../avatarrt/voice_input.py) · [轮次与媒体](../avatarrt/session.py) · [可替换的适配器接口](../avatarrt/adapters/contracts.py) |
| 本机推理 | [对话](../avatarrt/adapters/dialogue/) · [语音合成](../avatarrt/adapters/tts/) · [人物模型](../avatarrt/adapters/avatar/) · [工作线程](../avatarrt/adapters/worker.py) |
| 浏览器 | [通话页](../avatarrt/web/app.js) · [设备](../avatarrt/web/microphone.js) · [音频时钟](../avatarrt/web/playback-schedule.js) · [录制](../avatarrt/web/recording.js) |
| 联调与验证 | [协议与探针](protocol.md) · [示例](../examples/) · [自动测试](../tests/) |

安装包只提供网关、网页与适配器源码。本机推理服务的环境、权重、原片、缓存和运行日志均留在仓库外。服务模块可以通过 `python -m avatarrt.adapters.tts.<模型>.worker` 和 `python -m avatarrt.adapters.avatar.<模型>.worker` 启动，既有的 `<模型>_worker` 命令继续兼容。

## 一次通话

1. 浏览器先加载服务状态和一张人物预览。麦克风授权成功后才发起 WebSocket 连接，网关在握手时占用一个名额，并向内置人物服务申请当前人物。并发通话共用已加载的人物，各自维护音色、收音状态、历史、媒体偏移与取消任务。切换人物前须释放其他通话。第三方驱动可以只实现下方的待机图与渲染接口。
2. 开麦会建立独立的语音活动检测器。自由对话根据停顿断句，按住说话在首次检测到人声后等待松手提交整段。网关为每次转写发放一次性引用，浏览器只提交当前引用。收音过程中，客户端可请求网关定期确认已收到的包数。提前识别只在正式分句和预识别的波形逐样本相同时复用结果。
3. 收到新语音或手动打断时，会话使旧轮失效并关闭上游迭代器，浏览器停止已安排的声音、丢弃迟到画面。只有收到 `played` 才保存本轮问答，最多保留八轮，断开后清空。连接退出时最多等一秒回收轮次，适配器应在取消时主动停止推理。运行中的原生内核可能要到下个可取消点才返回。
4. 每帧画面携带相同时间段的 PCM。客户端以 Web Audio 输出时间确定绘制时机，发送已播放的音频采样偏移。服务端最多提前发送一秒，积压后等不到进度会终止本轮。浏览器缓冲可选 80、160、320、480 毫秒。断供后会把小于 320 毫秒的缓冲逐次加倍至 320 毫秒。
5. 人物服务始终返回 JPEG。可选的 [VP8 编码器](../avatarrt/vp8.py) 在网关按轮创建，使用与会话上限相同大小的独立线程池，第一帧为关键帧，浏览器支持 WebCodecs 时才使用。待机时用原片帧循环，恢复说话按当前相位接续。

## 人物驱动服务接口

内置人物服务随 AvatarRT 分发。部署时安装所选后端的软件包，并准备对应权重和人物视频。 [人物后端](avatar-backends.md)

替换人物驱动模型时，在新服务中实现以下接口，并通过 `--avatar-url` 配置服务地址。

- `GET /idle.jpg?frame=N` 返回原片第 N 帧的 JPEG，默认第 0 帧。响应头 `X-Avatar-Frames` 和 `X-Avatar-Fps` 分别给出原片帧数和帧率（25 fps）。只提供单张待机图的服务仍可使用。
- `POST /render?start_frame=0` 以 `application/octet-stream` 接收单声道 22,050 Hz PCM16LE。以 `application/x-ndjson` 返回 `{"type":"frame","index":0,"jpeg":"..."}`，其中 JPEG 为 Base64，每个句段的索引从零开始。每 40 毫秒音频对应一帧，末尾不足 40 毫秒也返回一帧。成功时以 `{"type":"done","frames":1}` 结束，`frames` 为本次帧数。

启用 `--avatar-emotions` 后，整句和流式请求都可在查询串中附带 `expression` 和 `previous_expression`。值是 URL 编码的[单个表情对象](protocol.md#按句段设置表情)，每项最多 512 字符。后一项只与当前表情一起传递，帮助同一轮内的相邻句段过渡。服务在读取 PCM 或升级 WebSocket 前校验。没有这些参数时保持原请求格式。[LiveTalking](livetalking.md) 的待机循环独立生成，`start_frame` 不参与表情寻址。

### 流式人物驱动

启动时指定 `--avatar-input stream` 可使用人物服务的 `/render-stream?start_frame=N`。每句建立一条 WebSocket 连接。客户端先送一个二进制 PCM16LE 块（22,050 Hz、单声道、最多四个视频帧时长）。服务按顺序返回零至多个二进制画面，每个画面以四字节无符号大端序索引开头，随后是 JPEG。在 `stream` 模式下收到文本 `ready` 后发送下一块。实验性 `--avatar-input pipeline` 使下一块可以与当前渲染重叠，服务仍须按输入顺序返回画面与 `ready`。句末客户端发送 `end`，服务交付剩余画面并返回 `done`。取消直接关闭连接，丢弃未播放的数据。整句服务继续使用默认的 `--avatar-input phrase`。

输入块可以落在任意完整 PCM 样本处。Wav2Lip 在每句内保持重采样状态，在同一个 16 kHz 时间轴上计算包含前后文的梅尔频谱。足够生成一批画面时立即返回，只在句尾补齐模型所需的前瞻。每个视频帧与原始 PCM 的 882 个样本配对，不足一帧的尾部按实际样本数播放。

## 对话与语音合成服务

[对话客户端](../avatarrt/adapters/dialogue/http_dialogue.py)向 `--llm-url` 提交聊天补全请求，包含角色、当前语音转写和最多八轮播完的历史。请求按紧凑 UTF-8 JSON 编码，超过 64 KiB 时仅在该次请求中依次移除最旧的完整问答对。服务以 `text/event-stream` 返回 `choices[0].delta.content` 增量。以 `finish_reason="stop"` 或 `[DONE]` 正常结束。明确返回 `length`、过滤或其他未完成原因时终止本轮，即使已播放部分片段也不写入历史。仅返回 `[DONE]` 的服务应自行检查输出是否完整。

请求的生成上限为 160 token。兼容服务可能忽略该值，因此网关另设整轮上限。回答最多 2,048 个 Unicode 码点，解压后的 SSE 流最多 1 MiB、2,048 行（含心跳及空行），单事件的数据行合计最多 128 KiB。超限时结束本轮，未播完的回答不会进入历史。

[合成客户端](../avatarrt/adapters/tts/http_speech.py)向 `--tts-url` 按可朗读的句段发送请求。合成开始后收到的单独句末标点不会触发额外合成。对话服务应直接生成适合朗读的短句。

### 流式语音合成

`--tts-format wav` 保留整句 WAV 接口。`--tts-format pcm` 在同一合成地址请求 `"stream": true` 和 `"response_format": "pcm"`。服务以 `application/octet-stream` 返回连续的单声道有符号 PCM16LE，并在 `X-PCM-Rate` 响应头中给出原采样率。HTTP 块边界可以落在样本中间。适配器拼齐样本并连续重采样到 22,050 Hz，仅在正常结束时排空转换器。中途断连或奇数字节结尾会使本轮失败。只返回 WAV 的服务不需要修改。

`--tts-format pcm-24k` 用于只接受 `model`、`input`、`voice`、`response_format` 的兼容服务。返回单声道 24 kHz PCM16LE，可省略采样率头。服务端错误、断连或不完整的样本会终止本轮。具体配置见[更换模型与服务](module-swaps.md)。

## 验证

```sh
python -m unittest discover -s tests -v
node --test tests/*.mjs
```

测试覆盖轮次历史、样本偏移、适配器替换、迟到媒体和转写、语音切段、音频重采样、人物帧顺序、请求取消及错误后的下一轮恢复。
