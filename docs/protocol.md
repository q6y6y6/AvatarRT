# 实时语音网关协议

一个 WebSocket 对应一次通话。客户端发送麦克风采样，由网关自动断句或在松手时提交整段录音。网关完成转写后，客户端引用该转写发起一轮回复。音频播放进度控制后续媒体发送，只有播完的轮次才进入对话历史。

## 连接前检查

独立网关默认监听 `127.0.0.1:8765`，RTX 3060 启动脚本默认使用 `19380`。浏览器从同一来源访问。携带 `Origin` 的请求须与网关来源或明确配置的 `--public-origin` 匹配，否则返回 403。来源校验不提供用户身份认证。跨机器访问应使用受控的本机端口转发或带访问控制的 HTTPS 代理。

| HTTP 请求 | 用途 |
| --- | --- |
| `GET /` 和 `GET /assets/{file}` | 通话页和静态资源。首页可能重定向以补充 `buffer_ms`。 |
| `GET /health` | 网关存活时返回 200 和 `{"status":"ok"}`。 |
| `GET /ready` | 并行检查对话、合成和人物服务，全部就绪返回 200，否则返回 503。查看 `services` 定位异常。`sessions` 包含握手中的连接，达到 `max_sessions` 时仍可能就绪。 |
| `GET /api/capabilities` | 返回 `voice`、`voice_ack`、`voice_hold`、`voice_pause_ms`、`binary_media`、`video_codec`、`library`、`speakers`、`emotions`、`buffer_ms` 和 `max_sessions`。 |
| `GET /avatar/idle.jpg?frame=0` | 读取非负序号的待机 JPEG，`X-Avatar-Frames` 和 `X-Avatar-Fps` 给出总帧数和帧率。 |
| `GET /metrics` | Prometheus 文本。`avatarrt_first_frame_seconds` 从服务端接受提问计至首次媒体写入完成，未计入语音切段、识别和终端播放。 |

`library=true` 时可调用[人物库接口](avatar-library.md#网页管理接口)。人物 ID 是 64 位小写十六进制串，准备任务 ID 是 32 位小写十六进制串。选择就绪人物后在下一次连接生效。人物驱动、对话和合成服务的内部接口见[架构文档](architecture.md)。

内置人物库的列表项带有 `deletable`。调用 `PATCH /api/avatars/{id}` 并发送 `{"name":"新名称"}` 可重命名。用户确认删除后才能调用 `DELETE /api/avatars/{id}`。后端会再次检查使用状态，受保护时返回 409，请刷新列表。网关启用 `--no-library` 后，所有人物库管理接口均返回 404。

## 第一轮通话

连接 `ws://127.0.0.1:8765/ws?media=binary`。以下是一次示意交换，每行 JSON 是独立的 UTF-8 文本消息。采样和音画包各用独立的二进制消息。示例假定这次回复为半秒，客户端合并回报进度。

```text
客户端 → {"type":"voice_start","capture":1}
网关   → {"type":"voice","state":"listening","capture":1,"revision":1}
客户端 → 连续发送麦克风数据，每 32 ms 一包
网关   → {"type":"voice","state":"speaking","capture":1,"revision":2,"stopped_turn":null}
客户端 → 继续发送语音及句末的自然静音
网关   → {"type":"voice","state":"recognizing","capture":1,"revision":2}
网关   → {"type":"voice","state":"transcript","capture":1,"revision":2,"text":"三加五是多少？"}
客户端 → {"type":"ask","turn":1,"voice":{"capture":1,"revision":2}}
网关   → {"type":"text","turn":1,"text":"八。"}
网关   → 12 个完整音画包，每包 882 个采样，首包的 offset 和 source_frame 均为 0
网关   → 最后一包含 441 个采样，包头为 [1,10584,12,882]
网关   → {"type":"end","turn":1}
          等待音频输出累计到 11025 个采样
客户端 → {"type":"media_progress","turn":1,"offset":11025}
客户端 → {"type":"played","turn":1}
```

在连接地址额外指定 `&portrait=1`，网关会先发送 `{"type":"portrait","portrait":...}`。内置人物库提供 `active`、`name`、`error`，不支持人物租用的兼容服务会返回 `portrait:null`。默认不发此消息。HTTPS 页面使用 `wss`。

客户端宜在获得麦克风授权后再申请连接，并使用 `portrait=1` 等待首条人物消息再发 `voice_start`。加载期间可直接关闭连接释放名额。如果先发指令又立刻挂断，旧客户端可能需要等待加载完成或达到 15 秒握手时限。

### 采集与确认

- `capture`、`revision`、`turn` 使用 1 到 4294967295 的 JSON 整数。`offset` 和 `start_frame` 还允许 0。字符串、布尔值和浮点数无效。每次开麦建议使用新的 `capture`，每次成功发起的 `turn` 必须严格递增。`revision` 由网关提供，客户端原样引用。
- 收到 `listening` 后，每 32 ms 发送恰好 512 个 16 kHz、单声道、有符号 PCM16LE 采样，共 1024 字节。不要发送 WAV 文件头。默认自动断句，句末继续采集静音供 VAD 切段。单次发言最多 25 秒，转写最多 300 字。
- 自由对话可在 `voice_start` 中传整数 `pause_ms`，必须是 `voice_pause_ms` 数组提供的值。内置检测器提供 390、550、870 毫秒，省略时为 550。每次开麦独立选择，表示模型确认句尾所需的静音时长，实际断句时间还受窗口和音频内容影响。不与 `"hold":true` 同用。旧服务或没有这个能力的自定义检测器请省略该字段。
- 若能力包含 `voice_ack=true`，可在 `voice_start` 中传 `"ack":true`。网关发出 `listening` 后回报 `{"type":"voice_ack","capture":1,"frames":0}`，随后每收到 16 帧麦克风音频回报累计帧数，重新开麦从零计。内置网页在 96 帧未确认时停止采集、以 4008 关闭并提示重连，避免网络中断后继续排队发送。静音暂停期间没有新帧就不会累加。省略 `ack` 时收发顺序与上例一致。
- `ask.voice` 必须只含当前连接最新一次 `transcript` 的 `capture` 与 `revision`，只能消费一次。`ask` 不接受 `text`。下一次开口、重新开麦、匹配的 `{"type":"voice_stop","capture":1}` 或断开连接都会作废未消费的转写。`voice_stop` 用于关闭采集，不会提交当前片段。
- `ask` 还可带 `speaker` 和 `start_frame`。`speakers` 为空时省略 `speaker`，否则从列表精确选取名称，如 `"speaker":"Vivian"`。省略时使用默认音色。选择只影响本轮。部署者可用 `--tts-speakers` 声明额外名称，实际合成服务也须支持。`start_frame` 可传待机画面相位，网关会按首帧准备耗时推进相位。
- 回复中再次开口会打断旧轮。`speaking.stopped_turn` 指出被停止的轮次，没有时为 `null`。手动打断发送 `{"type":"stop","turn":1}`。客户端应立即停止旧音、清理缓冲并丢弃旧轮迟到的数据，无需等待 `end`。

### 按句段设置表情

仅当 `GET /api/capabilities` 返回非空的 `emotions` 时，才可以随 `ask` 发送 `expressions`。仍须引用本连接最新的语音转写。例如首段用半强度开心，第二段起混合开心、惊讶和平静。

```json
{
  "type": "ask",
  "turn": 1,
  "voice": {"capture": 1, "revision": 2},
  "expressions": [
    {"emotion": "happy", "strength": 0.5},
    {"mix": {"happy": 0.5, "surprise": 0.3, "neutral": 0.2}, "strength": 1}
  ]
}
```

- 序列含 1 到 32 项，与本轮下行 `text` 事件逐项对应。最后一项可重复使用，多出的项随本轮结束丢弃。省略整项 `expressions` 时 LiveTalking 从原貌开始。下一轮独立选择。
- 每项只能有 `emotion` 或 `mix` 之一，另可有 `strength`。名称必须来自 `emotions`。混合权重为 0 到 1 的数值，总和大于 0 且不超过 1，剩余份额归平静。
- 强度范围为 0 到 1。0 回到原貌，省略时单表情采用模型推荐值，混合采用 1。表情数据只发给人物渲染服务。其他字段、未知表情、越界数值及非数组序列按协议错误处理。整个控制消息仍受 8192 字节上限限制。

### 按住说话

能力接口返回 `voice_hold=true` 时，可在 `voice_start` 中加上 `"hold":true`。省略或设为 `false` 时仍自动断句。每次按下使用新的 `capture`。下面以录入 20 帧为例。

```text
客户端 → {"type":"voice_start","capture":2,"ack":true,"hold":true}
网关   → {"type":"voice","state":"listening","capture":2,"revision":3}
网关   → {"type":"voice_ack","capture":2,"frames":0}
客户端 → 每 32 ms 发送一帧，直到松手
网关   → {"type":"voice","state":"speaking","capture":2,"revision":4,"stopped_turn":null}
网关   → {"type":"voice_ack","capture":2,"frames":16}
客户端 → 发完最后一帧后发送 {"type":"voice_commit","capture":2}
网关   → {"type":"voice","state":"recognizing","capture":2,"revision":4}
网关   → {"type":"voice","state":"transcript","capture":2,"revision":4,"text":"几点了？"}
客户端 → {"type":"ask","turn":2,"voice":{"capture":2,"revision":4}}
```

- 检测到语音才发送一次 `speaking` 并打断旧回复。停顿不触发识别。松手时将不足一帧的尾部补零再提交，无需附加句尾静音。网关按整段录音识别一次。
- `voice_commit` 后停止该段计数，不补发不足 16 帧的 ACK。重复提交、旧采集编号的提交、自动模式下的提交均忽略。提交或停止后，直到下一次开麦，迟到的音频帧也会忽略。二进制帧不带采集编号，重新开麦前应丢弃上一段待发数据。
- 取消时发送 `{"type":"voice_stop","capture":2}`。匹配的停止命令或新开麦都会丢弃旧录音、取消未完成的识别并作废未提交的转写。要保留本轮，请在下一次开麦前发出 `ask`。
- 录音总长包含静音和补齐的尾帧，25 秒内最多 781 帧。第 782 帧、未检测到语音、检测或识别失败时，网关发送带 `stopped:true` 的 `voice` 错误事件。客户端应清空录音与未确认帧计数，下一次按下时重新开麦。

### 下行音画与播放确认

每个可朗读句段先发 `text`，再发对应的音画包。`media=binary` 的每个包以四个无符号 32 位大端整数开头。

| 字节位置 | 字段 | 含义 |
| --- | --- | --- |
| 0–3 | `turn` | 所属轮次 |
| 4–7 | `offset` | 本包首个音频采样的轮内位置，从 0 开始 |
| 8–11 | `source_frame` | 人物原片相位，用于衔接待机画面 |
| 12–15 | `pcm_bytes` | 后续 PCM 的字节数，正偶数，最多 1764 |
| 16 起 | PCM 与 JPEG | 先读取 `pcm_bytes` 字节的 22,050 Hz 单声道 PCM16LE，剩余为一张 JPEG，最多 512 KiB |

视频为 25 fps，通常每包 40 ms、882 个采样。各句末可含短包，下一包从 `offset + pcm_bytes / 2` 继续。省略 `media` 或指定 `media=json` 时，下行用 `type=media` 的 JSON，包含 `turn`、`offset`、`source_frame`、`rate` 和 Base64 编码的 `pcm`、`jpeg`。两种模式的上行麦克风数据都用二进制。

按实际音频输出时钟持续回报 `media_progress`，`offset` 为累计已播放的采样数。可合并多包，建议每 40 至 200 ms 回报一次。网关最多提前发送 22050 个采样。旧轮、未前进或超过已发送范围的进度会被忽略。若发送窗口满后 15 秒仍无法继续，本轮会失败。

`end` 代表生成结束。收到它且本地音频全部播完后才发一次 `played`，无需等待额外回执。网关仅在此时把问答计入最近八轮历史。停止、断线或失败的轮次不要确认。下一轮可沿用当前麦克风采集。

### 可选的 VP8 编码

默认二进制流的画面使用 JPEG。网关可在 CPU 上将回答画面转成 [VP8](https://www.w3.org/TR/webcodecs-vp8-codec-registration/)，降低下行带宽。此模式增加解码与有损重编码开销，先在实际分辨率和网络下测量。音频、待机画面和人物服务接口保持不变。

- 单独安装网关时用 `python -m pip install '.[vp8]'`，启动时加 `--video-codec vp8`。RTX 部署时在工作目录执行 `env/bin/python -m pip install 'av>=17,<18'`，再将 `AVATARRT_VIDEO_CODEC=vp8` 写入配置文件，重启服务。
- 仅当能力接口声明 `video_codec=vp8` 且浏览器支持 [WebCodecs 解码](https://developer.mozilla.org/en-US/docs/Web/API/VideoDecoder/configure) 时，内置页面才使用 `/ws?portrait=1&media=vp8`。地址栏加 `?media=binary` 可强制保留 JPEG。未开启时网关拒绝 VP8 握手。
- 包头与 PCM 同上，末尾为单个原始 VP8 帧。每轮首帧为关键帧，随后至少每 50 帧一幅关键帧。帧体第一个字节的最低位为 0 表示关键帧，为 1 表示预测帧。必须按序解码，按 `offset / 22050` 秒排程。打断后丢弃整个旧轮解码器。

### 异常处理

| 信号 | 处理 |
| --- | --- |
| `type=voice, state=error` | 本次检测或转写失败，查看 `text`。若 `stopped=true` 则重新开麦。 |
| `type=error` 并带 `turn` | 转写已过期、生成失败或播放超时。清理对应轮次，重新说话。 |
| HTTP 400 或 403 | 核对 WebSocket 升级、媒体模式和请求来源。 |
| 客户端关闭码 4008 | 内置网页未及时收到收音确认。连接彻底断开时，服务端可能收不到这个关闭码。 |
| 关闭码 1008 或 1009 | 检查命令、编号、音色、麦克风帧格式与消息大小。单个上行消息上限 8192 字节。 |
| 关闭码 1013 | 会话已满、人物占用或客户端接收过慢。释放不用的连接并退避重试。 |
| 关闭码 1011 或 1001 | 检查人物服务或网关是否已停止。恢复后重新建连，旧连接的编号和历史无法续用。 |

## 用单句语音测量到达时间

安装[基础依赖](installation.md)，启动自己的网关和上游。仅使用获准发送给这些服务的单句录音。以下[开发示例](../examples/voice_probe.py)从仓库根目录运行，读取本机 WAV 并按麦克风时钟模拟输入。

```sh
python examples/voice_probe.py question.wav --port 8765
```

要求 16 kHz 单声道 PCM16 WAV，最长 25 秒。尾帧补零并继续发送至多约一秒静音。可用 `--speaker` 选择已公布的音色。客户端只连接指定的本机网关，输出一行 JSON，不输出录音内容、文字、图片或服务地址。

| 字段 | 测量口径 |
| --- | --- |
| `transcript_ms` | 从模拟输入尾音到收到转写 |
| `first_media_ms` | 从模拟输入尾音到收到首个音画包，可能含静音 |
| `first_audible_packet_ms` | 从模拟输入尾音到收到首个归一化 PCM 均方根大于 0.004 的音画包 |
| `ask_to_media_ms` | 从提交转写编号到首个音画包到达 |
| `frames`、`audio_ms` | 收到的总帧数和按实际采样数换算的音频时长 |

尾音取模拟麦克风时间轴上最后一个绝对幅度达到满量程 1% 的采样末端。背景噪声和过长停顿会影响这个估计。客户端用虚拟播放时钟回报进度，既不解码画面也不播放声音。**这些数字只反映网关数据到达，无法代表浏览器缓冲、音频设备或扬声器延迟。** 单次收包等待上限为 30 秒，整轮预算 120 秒。无有效语音、异常分段、协议错误或超时会以非零状态退出，统计时应单独报告失败次数。
