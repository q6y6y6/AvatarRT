# 人物驱动源码

人物驱动接收合成语音，生成与语音同步的画面。要部署或切换模型，请看[人物驱动指南](../../../docs/avatar-backends.md)。

## 三个模型的入口

从 `worker.py` 看服务如何启动，再读 `renderer.py` 了解人物准备和画面生成。

| 模型 | 启动服务 | 处理素材和生成画面 |
| --- | --- | --- |
| Wav2Lip | [`wav2lip/worker.py`](wav2lip/worker.py) | [`wav2lip/renderer.py`](wav2lip/renderer.py) |
| MuseTalk | [`musetalk/worker.py`](musetalk/worker.py) | [`musetalk/renderer.py`](musetalk/renderer.py) |
| Ditto | [`ditto/worker.py`](ditto/worker.py) | [`ditto/renderer.py`](ditto/renderer.py) |

Ditto 的 [`build_engines.py`](ditto/build_engines.py) 用于构建 TensorRT 引擎。[`ditto/_vendor/`](ditto/_vendor/) 包含随 AvatarRT 分发的 Ditto 推理源码，包括动作生成、图像合成和 TensorRT 加速。 [第三方来源与许可](../../../THIRD_PARTY_NOTICES.md)

## 共用代码

- [`http_avatar.py`](http_avatar.py) 是框架连接人物服务的客户端。[`phrase_service.py`](phrase_service.py) 提供 MuseTalk 和 Ditto 共用的渲染端点。 [人物服务接口](../../../docs/architecture.md#人物驱动服务接口)
- [`library.py`](library.py) 管理人物导入、准备任务和选择。[`portrait.py`](portrait.py) 处理视频帧和脸部贴回。[`sfd/`](sfd/) 是 Wav2Lip 和 MuseTalk 共用的人脸检测实现。

目录中的 `*_worker.py` 文件保留旧版启动命令，并转到上表列出的入口。
