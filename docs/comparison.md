# AvatarRT 与 LiveTalking 的使用差距

对照版本为 [AvatarRT 4917032](https://github.com/q6y6y6/AvatarRT/tree/4917032) 与 [LiveTalking c726943](https://github.com/lipku/LiveTalking/tree/c7269433a2b6ecebcd9342445d2ecc882c98b0da)。以下记录基线，不把后续实验算作已发布能力。P0 阻碍首次独立使用，P1 影响应用接入或稳定运行，P2 取决于特定输出场景。

| 用户任务 | AvatarRT 证据与限制 | LiveTalking 对照入口 | 优先级与验收条件 |
| --- | --- | --- | --- |
| 从空环境安装 | [Mac](https://github.com/q6y6y6/AvatarRT/blob/4917032/docs/local-setup.md) 和 [3060](https://github.com/q6y6y6/AvatarRT/blob/4917032/docs/rtx3060.md) 已有实机部署记录；基线 Linux 依赖作者预装环境 | [README 安装与模型下载](https://github.com/lipku/LiveTalking/blob/c726943/README.md)、Dockerfile | P0：两端仅用公开指南完成首轮通话，记录耗时与人工补救 |
| 替换人物和模型 | [适配器验证](https://github.com/q6y6y6/AvatarRT/blob/4917032/docs/module-swaps.md)与视频入口已存在；源码、权重、素材须分别获取。IndexTTS、Ditto 未包含在本次基线 | [人物管理 API](https://github.com/lipku/LiveTalking/blob/c726943/docs/avatar_api.md) | P0：按清单准备素材，替换一个正脸视频后可见新人物 |
| 浏览器对话 | [Web 客户端](https://github.com/q6y6y6/AvatarRT/blob/4917032/avatarrt/web/app.js)支持麦克风、历史和打断；已有[录音回放结果](https://github.com/q6y6y6/AvatarRT/blob/4917032/docs/rtx3060.md) | [浏览器客户端](https://github.com/lipku/LiveTalking/tree/c726943/web) | P0：两端连续三轮问答、播报中插话、重启后再次成功 |
| 接入第三方应用 | [WebSocket 入口](https://github.com/q6y6y6/AvatarRT/blob/4917032/avatarrt/__main__.py)及首方客户端可读，缺独立客户端调用示例 | [公开 API 说明](https://github.com/lipku/LiveTalking/blob/c726943/docs/api.md) | 后续：独立示例能发起、打断并结束会话，说明错误和事件顺序 |
| 输出至直播软件 | 基线 WebSocket 传送音画，由浏览器播放；未发现 RTMP 或虚拟摄像头输出 | [WebRTC、RTMP、虚拟摄像头实现](https://github.com/lipku/LiveTalking/tree/c726943/streamout) | P2：选定目标后，由实际接收端连续接收同步音画并验证断开清理 |
| 同时服务多个用户 | 每条 WebSocket 建立独立 [Session](https://github.com/q6y6y6/AvatarRT/blob/4917032/avatarrt/session.py)，模型服务共享；已有数据只覆盖单用户 | [会话管理器](https://github.com/lipku/LiveTalking/blob/c726943/server/session_manager.py) | 后续：双客户端同时问答、交叉打断与断开，检查音画及历史不串线，报告容量 |
| 定位启动失败 | [3060 控制脚本](https://github.com/q6y6y6/AvatarRT/blob/4917032/scripts/rtx3060)有所有者、端口、就绪和回滚检查；Mac 为独立终端服务 | [服务入口](https://github.com/lipku/LiveTalking/blob/c726943/app.py)及 README 故障入口；未实测其恢复语义 | P0：缺模型、不可读素材、端口冲突和子服务失败均可定位，已有进程不被误停 |
| 比较稳定性与延迟 | [测试](https://github.com/q6y6y6/AvatarRT/tree/4917032/tests)及[同机实验](https://github.com/q6y6y6/AvatarRT/blob/4917032/docs/latency-quality-3060.md)覆盖首音、有效口型、插话与欠载。候选版固定播放首音 640 ms，对照 353 ms；手动停音 32 ms，对照 213 ms（中位数） | [ASR 测试](https://github.com/lipku/LiveTalking/tree/c726943/tests) 和同机实验中的 WebRTC 对照 | P1：用相同素材和配置复测当前默认版，同时报告 P50、P95、欠载、显存与未完成样本 |

当前交付重点是单用户网页对话中的人物导入与切换。独立客户端和多会话并发留待后续。只有明确需要直播推流或摄像头输出时才扩展媒体后端。不同传输路径和候选参数下的历史数据不能证明整体性能领先。

## 本轮部署复核（2026-12-10）

Mac 为 Apple Silicon、macOS 27.2.1、Python 3.12.15；Linux 为 WSL2、RTX 3060 12 GiB、驱动 621.24、Python 3.12.16。均使用 Edge 无头浏览器，将相同录音注入页面采音链路。以下覆盖真实模型、网络、合成与浏览器播放调度；实体麦克风授权和扬声器听感仍需人工验收。

| 检查 | Mac | RTX 3060 |
| --- | --- | --- |
| 环境与素材 | 新建框架、MLX-LM、MLX Audio 和人物模型环境。人物依赖从软件包缓存安装，对话权重从公开源下载；合成、识别、人物权重及视频复用本地素材 | 新建部署目录，复用已准备的离线模型与依赖。服务器 DNS 无法解析软件源，在线安装步骤待联网实机验证 |
| 三轮与重启 | 首次和四服务重启后均识别三个问题，正确回答 8 和 13，成功打断；首次冷启动问答首音约 32 秒 | 首次和四服务重启后均通过相同检查；插话至旧音停止分别为 358、379 ms |
| 故障定位 | 检查三个后端的 HTTP 就绪，首次实际合成验证惰性模型加载 | 缺模型、缺视频、无读取权限均指出具体路径；19382 端口冲突保留原监听进程；合成子进程故意退出后四项服务均 inactive，修正后同命令成功 |
| 仍待验证 | 不使用已有权重缓存的完整下载时间、真实设备授权 | 全新在线环境从克隆到首次通话的耗时、真实设备授权 |

两台机器在插话后均无旧轮音频再次入队或旧轮说话帧迟到绘制。出现过超过 80 ms 的播放间隙，未据此得出无欠载或优于其他框架的结论。回归命令为 `python -m unittest discover -s tests`（51 项，4 项跳过）和 `node --test tests/*.mjs`（9 项通过）。
