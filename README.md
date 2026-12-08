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

## 代码入口

- [模型接口与本地后端](avatarrt/adapters.py) 定义三种能力。对话适配器逐段返回文本，语音适配器产出 22,050 Hz 单声道 16 位小端 PCM，人物驱动为每块音频返回嘴部开合值。本地 TTS 按文本段合成，再分块传输。
- [会话核心](avatarrt/session.py) 为每个连接维护活动轮次，在取消后拒收迟到的推理结果，并在播放确认后保存最近八轮问答。关闭会话时会主动关闭支持 `aclose()` 的迭代器，最多等待一秒。异步适配器负责响应取消并释放本轮资源。
- [服务入口](avatarrt/__main__.py) 组装适配器，通过 WebSocket 传递问题、控制指令和媒体。扩展对话后端时，在此处登记名称即可通过启动参数选择。
- [浏览器播放](avatarrt/web/app.js) 用 Web Audio 调度 PCM，并按同一播放时钟驱动嘴型。起播和断供后会累计约 160 毫秒音频再播放，收到结束消息后会播放剩余音频。打断时清空缓冲、停止已安排的音源，并按轮次过滤旧消息。

模块装配参考 OpenAvatarChat 的 handler 机制，回复音频同时供播放与人物驱动的路径参考 LiveTalking。两套后端均可独立于这些参考项目运行。[OpenAvatarChat](https://github.com/HumanAIGC-Engineering/OpenAvatarChat) · [LiveTalking](https://github.com/lipku/LiveTalking)

## 验证

```sh
python -m unittest discover -s tests -v
```

测试覆盖轮次历史、样本偏移、适配器替换、取消时迟到的音频、连接中断与模型错误后的恢复。当前输入为文字，演示头像使用能量驱动的简易动画。
