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

- [网页人物库](docs/avatar-management-design.md)支持从视频准备人物，并为下次通话选人。
- [人物后端](docs/avatar-backends.md)介绍 Wav2Lip、Ditto 和 MuseTalk 的选择、部署及实测。
- [架构与模型接入](docs/architecture.md)涵盖模块边界、人物驱动接口和回归测试。
- [模块替换验证](docs/module-swaps.md)列出五类模块的启动参数、实测结果和验证范围。
- [性能实验索引](docs/performance.md)列出测试配置、测量方法与适用范围。
- [与 LiveTalking 的能力对照](docs/comparison.md)记录两者的部署、集成与媒体输出差异。

当前推荐单用户、浏览器 WebSocket 通话。模型、权重和人物素材需另行准备，使用条件见[模型清单](docs/models.md)。

## 许可证

[MIT License](LICENSE)
