# AvatarRT

在浏览器里和数字人实时通话。开启麦克风后直接说话，停顿时数字人回答，播报中再次开口就能打断。习惯边想边说时，可在“设备与播放”中选择按住说话，松开后再回答。前端只接收语音提问，可显示字幕、导出对话记录和录制数字人的回答。

- **本机推理**　语音检测、识别、对话、合成和口型驱动可以全部在一台服务器上运行。
- **人物与声音**　导入有权使用的单人视频，选择 Wav2Lip、MuseTalk 或 Ditto。通话中可为下一轮切换音色。
- **音画同步**　用音频播放时钟绘制画面。默认发送二进制 JPEG 与 PCM，可选 VP8 降低视频流量。

## 开始通话

| 已有环境 | 从这里开始 |
| --- | --- |
| Linux 或 WSL2，RTX 3060 12 GiB | [安装四个本机服务](docs/deployment/linux-rtx3060.md) · [模型与 25 fps 人物视频](docs/models.md) |
| Apple Silicon Mac | [使用 MLX 与 MPS](docs/deployment/apple-silicon.md) |
| 已有对话、合成与人物服务 | [只安装 Python 网关和内置网页](docs/installation.md) |

Linux 首次部署时，先准备[有权使用的人物视频和 Wav2Lip256 权重](docs/models.md)。下面在包含 `repo/`、`models/` 和 `assets/` 的目录执行。首次安装命令会创建 Python 环境并联网补齐参考模型。用 ZIP 解压时，如脚本缺少执行权限，先执行 `chmod u+x repo/scripts/rtx3060`。

```sh
python3.12 repo/scripts/setup_3060.py --fetch-models
repo/scripts/rtx3060 doctor
repo/scripts/rtx3060 start
repo/scripts/rtx3060 status
```

四项服务就绪后，打开 [本机通话页](http://127.0.0.1:19380/)，点击“开启麦克风”，看到“正在监听”后说话。远程服务器请先做 [SSH 转发](docs/deployment/linux-rtx3060.md#第一次通话)。结束使用后运行 `repo/scripts/rtx3060 stop`。

## 使用与接入

| 我想做什么 | 文档 |
| --- | --- |
| 换设备、打断、录制或恢复通话 | [通话操作](docs/studio.md) · [人物库](docs/avatar-library.md) |
| 选择模型、音色与显存配置 | [人物驱动](docs/avatar-backends.md) · [替换模型服务](docs/module-swaps.md) |
| 在通话中按句段控制表情 | [LiveTalking 接入与部署](docs/livetalking.md) · [表情协议](docs/protocol.md#按句段设置表情) |
| 接入自己的语音客户端 | [WebSocket 协议](docs/protocol.md) · [语音探针](examples/voice_probe.py) · [WebRTC 实验示例](examples/webrtc/README.md) |
| 评估响应速度、排查停顿 | [3060 实测与对照](docs/performance.md) · [健康检查和 HTTPS](docs/operations.md) |
| 阅读源码或参与开发 | [架构和接口](docs/architecture.md) · [安装与测试](docs/installation.md#开发验证) · [更新记录](CHANGELOG.md) |

默认同时允许一通对话。预览人物和等待授权不占用名额，挂断后释放名额。提高会话上限后，不同通话拥有独立历史，共享当前人物与计算资源。网关没有内置账号系统，对外服务前请配置访问控制。

## 授权

AvatarRT 自有代码采用 [MIT](LICENSE)。[第三方代码](THIRD_PARTY_NOTICES.md)、模型、音色和人物素材有各自的使用条件。[Wav2Lip 上游](https://github.com/Rudrabha/Wav2Lip#license-and-citation)限制开源版本的商业使用。用于产品前请逐项核对许可与人物授权。
