# RTX 3060 人物渲染复测

2026-12-11，代码基线 `d43c940`。在线服务运行 `eaa2c2f`，两次提交之间只有文档变动。部署使用 WSL2 和 12 GiB RTX 3060。

## 模型来源

部署文件按 SHA-256 核验。MuseTalk 1.5 的 UNet、Whisper tiny 和 VAE 与各发布方文件相符。Ditto 的六个 PyTorch 主模型、五个辅助模型和 warp ONNX 与上游相符。Ditto 的 warp ONNX 摘要为 `88f829070c6f5671f809e5ac4825320a8096fb0484fe72a67038d5515e52dba9`。仓库构建脚本拆分 warp 图，从 decoder.pth 导出十帧 decoder，再用 TensorRT FP16 构建四个引擎。部署目录指向对应验收工作区；验收脚本包含引擎构建步骤。文件摘要核验覆盖源权重，推理实现包含 AvatarRT 的改动。[MuseTalk](https://huggingface.co/TMElyralab/MuseTalk/tree/main/musetalkV15) · [Ditto](https://huggingface.co/digital-avatar/ditto-talkinghead/tree/main) · [构建入口](../avatarrt/adapters/avatar/ditto/build_engines.py)

## 固定音频同机对照

在 WSL2、RTX 3060 12 GiB 上单独启动每个 worker。每次切换前确认没有 GPU 计算进程且剩余显存超过 10 GiB。通过本机 HTTP 将同一份 2.96 秒 PCM 发往 `/render`，检查 74 帧的连续编号及结束事件。每组先运行一次预热，下表为随后三次的中位数。首帧耗时从请求发出算起，吞吐包含运动推理、绘制、JPEG 编码和读取响应。

| 后端与设置 | 首帧 ms | 整句 fps |
| --- | ---: | ---: |
| Ditto 512，PyTorch 运动模型，原贴回 | 819 | 12.89 |
| Ditto 512，PyTorch 运动模型，缓存遮罩并在有效区域混合 | 842 | 13.12 |
| Ditto 512，缓存遮罩，同机已有的组员 TensorRT 运动引擎 | 568 | 17.02 |
| Ditto 512，缓存遮罩，从官方 ONNX 在本机重建运动引擎 | 574 | 16.92 |
| MuseTalk 1.5，原 Whisper 窗口处理 | 267 | 14.91 |
| MuseTalk 1.5，只截取需要的隐状态行并在 GPU 堆叠 | 262 | 15.13 |

使用[组员仓库固定版本](https://github.com/anthony-rm/livetalking/tree/856e0c1059e21f381cc788d361c81b9f9970aa5b)。AvatarRT 基线已含混合 warp、十帧 decoder 和可选 LMDM 引擎加载。本次补齐独立构建，并验证现有部署未安装该运动引擎时实际走的是 PyTorch。[官方 LMDM ONNX](https://huggingface.co/digital-avatar/ditto-talkinghead/blob/main/ditto_onnx/lmdm_v0.4_hubert.onnx) 与本机构建输入的 SHA-256 均为 `ea6664518746a1c2e13db496ffe97216da715742be83e069a02cc86873c6dcfc`。未复制组员的模型二进制到仓库。

全尺寸遮罩缓存与区域混合仅带来小幅吞吐变化。另一种只缩小 NumPy 混合区域的方案在同次对照中为 12.63 fps，基线 12.70 fps，未采用。主要收益来自运动模型。保留 512 像素、相同批量和时间步数，原片画幅与 Wav2Lip 配置保持不变。组员的固定发送节奏针对其媒体输出路径，AvatarRT 的浏览器按音频时钟安排画面，本轮没有移植该开关。

## 网页三轮语音复测

在 Mac 的 Edge 中将同一组中文录音送入网页麦克风，经过真实的 ASR、Qwen 对话、TTS、人物 worker 和浏览器播放。第二轮播报时注入第三段录音进行插话。按每轮绘出的相邻说话帧计算 fps、超过 80 ms 的间隙数和最长间隙。每个版本只跑一组三轮，回答由模型生成，文本及音频时长不完全相同。首轮包含首次使用整条语音链路的开销。

| 版本 | 第一轮 fps / 间隙数 / 最长 ms | 第三轮 fps / 间隙数 / 最长 ms |
| --- | --- | --- |
| Ditto 基线 | 14.50 / 4 / 420 | 14.65 / 5 / 400 |
| Ditto 本机重建运动引擎及遮罩缓存 | 9.81 / 4 / 955 | 18.91 / 4 / 223 |
| MuseTalk 基线 | 14.13 / 6 / 455 | 13.62 / 4 / 732 |
| MuseTalk 在 GPU 截取 Whisper 窗口 | 15.36 / 4 / 422 | 13.69 / 4 / 818 |

四组均收到第三轮播放完成确认，无浏览器脚本错误，插话后未绘制旧轮画面。Ditto 优化版首轮四个跨批收帧间隔为 1263、1105、1055、767 ms，第三轮为 519、522、517、438 ms。浏览器收到下一批媒体之前已有明显间隔，单靠修改前端播放节奏无法补回未到达的画面。下一次应对同一段流式音频分别标记输入到齐、运动推理、warp、解码和发送的时间，重点排查第一次通话，并固定回复内容重复测量。MuseTalk 的单组网页结果同样未证明卡顿已经消除。
