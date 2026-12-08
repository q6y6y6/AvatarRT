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
    tts/            语音合成
    avatar/         人物驱动
  web/              浏览器界面、采音和播放
tests/              回归测试
configs/            预留的配置示例目录
assets/             预留的可公开演示素材目录
docs/               部署与模型接入文档
```

- ASR 接收完整语段并返回转写，VAD 接收 16 kHz 音频帧并返回说话状态和已完成的语段。启动入口分别装配识别器和 VAD 工厂，每次开启收音时创建独立的 VAD 实例。替换其中一个只需实现对应接口并在启动入口装配。[模型接口](../avatarrt/adapters/contracts.py)
- 对话适配器逐段返回文本，语音适配器产出 22,050 Hz 单声道 16 位小端 PCM。会话按句请求人物画面，把每帧 JPEG 与相同时间段的 PCM 成对交付。
- [会话核心](../avatarrt/session.py) 为每个连接维护活动轮次，在取消后拒收迟到的推理结果，并在播放确认后保存最近八轮问答。关闭会话时会主动关闭支持 `aclose()` 的迭代器，最多等待一秒。异步适配器负责响应取消并释放本轮资源。
- 服务入口组装适配器，通过 WebSocket 传递问题、控制指令和媒体。流式对话适配器管理生成请求、句段交付和取消。[服务入口](../avatarrt/__main__.py) · [流式对话适配器](../avatarrt/adapters/dialogue/http_dialogue.py)
- [浏览器播放](../avatarrt/web/app.js) 用 Web Audio 调度 PCM，并按同一播放时钟绘制对应画面。起播和断供后会累计约 320 毫秒音画再播放。音频输出推进时浏览器回报播放位置，后台标签页暂停绘制时也能继续播报，会话最多预送一秒音画。待机时浏览器缓存原片帧，按 25 fps 正放、倒放，等待回复时继续循环。首个说话帧根据待机位置和已用生成时间估算。浏览器用约 100 毫秒淡化切换时的姿态差异。播毕或打断后从实际显示的位置继续待机，打断时立即停止旧音并清空旧轮缓冲。

模块装配参考 OpenAvatarChat 的 handler 机制，回复音频同时供播放与人物驱动的路径参考 LiveTalking。[OpenAvatarChat](https://github.com/HumanAIGC-Engineering/OpenAvatarChat) · [LiveTalking](https://github.com/lipku/LiveTalking)

## 人物驱动服务接口

替换人物驱动模型时，在新服务中实现以下接口，并通过 `--avatar-url` 配置服务地址。

- `GET /idle.jpg?frame=N` 返回原片第 N 帧的 JPEG，默认第 0 帧。响应头 `X-Avatar-Frames` 和 `X-Avatar-Fps` 分别给出原片帧数和帧率（25 fps）。只提供单张待机图的服务仍可使用。
- `POST /render?start_frame=0` 以 `application/octet-stream` 接收单声道 22,050 Hz PCM16LE。以 `application/x-ndjson` 返回 `{"type":"frame","index":0,"jpeg":"..."}`，其中 JPEG 为 Base64，每个句段的索引从零开始。每 40 毫秒音频对应一帧，末尾不足 40 毫秒也返回一帧。成功时以 `{"type":"done","frames":1}` 结束，`frames` 为本次帧数。

## 验证

```sh
python -m unittest discover -s tests -v
node --test tests/*.mjs
```

测试覆盖轮次历史、样本偏移、适配器替换、迟到媒体和转写、语音切段、音频重采样、人物帧顺序、请求取消及错误后的下一轮恢复。
