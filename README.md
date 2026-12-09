# AvatarRT

AvatarRT 是一个面向实时数字人对话的模块化推理与交互框架。用户可在浏览器中通过麦克风连续对话，浏览器同步播放合成语音和人物画面。支持的语言取决于接入的模型及其配置。

## 功能

- 通过语音自动发起问答，支持在数字人播报时开口打断。
- 数字人待机时循环播放人物视频，开口时切换到与音频同步的口型画面。
- 可独立替换语音活动检测、语音识别、对话生成、语音合成和人物驱动模块。
- 支持在浏览器查看本次通话的转写和回答。

## 快速开始

[本机部署指南](docs/local-setup.md)提供 Apple Silicon Mac 上的安装、模型准备和启动步骤。

[RTX 3060 部署指南](docs/rtx3060.md)提供 Linux CUDA 服务的环境、启停和浏览器访问步骤。RTX 3060 默认使用通过同机复测的 160 ms 稳定配置。

## 文档

- [架构与模型接入](docs/architecture.md)涵盖模块边界、人物驱动接口和回归测试。
- [模块替换验证](docs/module-swaps.md)列出五类模块的启动参数、实测结果和验证范围。
- [RTX 3060 同机对照](docs/rtx3060-comparison.md)列出 AvatarRT 与 LiveTalking 的播放延迟、插话结果和显存占用。
- [首音优化复测](docs/first-audio-3060.md)比较整句渲染、流式人物驱动和流式语音合成，给出 RTX 3060 的推荐配置。
- [延迟与播放质量复测](docs/latency-quality-3060.md)给出 120 次同机对照、30 分钟连续对话和低延迟配置的适用限制。
- [Wav2Lip256 首音与插话恢复](docs/wav2lip-startup-3060.md)比较人脸预编码、供帧节奏和播放缓冲，附同机结果与两轮盲评的适用范围。
- 项目设计参考 [LiveTalking](https://github.com/lipku/LiveTalking) 和 [OpenAvatarChat](https://github.com/HumanAIGC-Engineering/OpenAvatarChat)。

## 许可证

[MIT License](LICENSE)
