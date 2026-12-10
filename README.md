# AvatarRT

AvatarRT 是面向实时数字人对话的推理与交互框架。打开浏览器，允许麦克风后即可和数字人连续对话。回答时同步播放语音和口型画面，用户可以随时开口打断。

- 在通话中查看语音转写和回答。
- 导入自己的单人视频，在网页人物库切换对话人物。
- 独立更换说话检测、语音识别、对话、语音合成或人物驱动模型。

## 部署

| 运行环境 | 安装指南 |
| --- | --- |
| Apple Silicon Mac | [在 Apple Silicon Mac 上部署](docs/deployment/apple-silicon.md) |
| Linux / WSL2，NVIDIA RTX 3060 12 GiB | [在 Linux RTX 3060 上部署](docs/deployment/linux-rtx3060.md) |

指南包含依赖、启动命令和首次通话的验收步骤。安装时按[模型与人物素材清单](docs/models.md)准备权重和一个 25 fps 单人正脸视频。当前部署指南面向单用户浏览器通话。

## 使用

- [管理人物库](docs/avatar-library.md)介绍导入视频、准备素材和选择下一次通话的人物。
- [选择人物驱动](docs/avatar-backends.md)介绍 Wav2Lip256、MuseTalk 1.5 和 Ditto 的配置。
- [更换模型或服务](docs/module-swaps.md)列出识别、合成、对话和人物服务的替换参数。

## 开发与源码

| 入口 | 用途 |
| --- | --- |
| [`avatarrt/`](avatarrt/) | Python 主程序源码，包含会话、模型适配器和浏览器界面。服务从 [`__main__.py`](avatarrt/__main__.py) 启动。 |
| [人物驱动源码](avatarrt/adapters/avatar/) | 查找 Wav2Lip、MuseTalk 和 Ditto 的服务入口和渲染实现。 |
| [架构与服务接口](docs/architecture.md) | 了解会话链路、媒体协议和回归测试命令。 |

## 许可证

项目代码采用 [MIT 许可证](LICENSE)。随仓库分发的第三方推理代码见[第三方声明](THIRD_PARTY_NOTICES.md)。模型权重适用各自的使用条款。
