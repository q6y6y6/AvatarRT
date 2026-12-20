# LiveTalking 人物表情接入

这个可选后端沿用 AvatarRT 的收音、转写、对话、语音合成、播放和打断流程。独立的人物进程调用 LiveTalking 的 Ditto 渲染器，按句段应用表情，向网关返回 JPEG。无需运行 LiveTalking 的 WebRTC 服务。

## 在页面中使用

在“设备与播放”中打开“回答表情”。默认的“原貌”使用素材的静止基准脸。选择开心、惊讶等表情后可调节强度。也可以选择第二种表情，拖动它的占比，再为平静保留一部分。例如，选开心和惊讶，将惊讶调为 30%、平静调为 20%，页面会显示开心 50%。

单表情的滑杆初始显示推荐值。厌恶和害怕为 8/16，悲伤和轻蔑为 12/16，其余为 16/16。未调节时由渲染器选择推荐强度。手动调到 0 会明确请求原貌。进入混合模式时强度从 16/16 开始，调整比例不会重置强度。

点击“添加下一段”可以排好顺序，网页最多提供 8 段。说话后，网关按实际朗读的句段依次使用表情。提前分句可能让一句话对应多个句段。最后一项延续到本轮结束。播放时修改设置会在下一轮生效，重连后回到原貌。表情由用户指定，当前没有从回答文本自动推断情绪。

## 准备运行环境

从 [Linux RTX 3060 部署工作目录](deployment/linux-rtx3060.md)开始，保留主环境、识别、对话和合成模型。这个后端不需要初始视频、Wav2Lip 或 S3FD。使用有权使用且来源可信的 LiveTalking 表情版本、已注册的人物和与目标 GPU 匹配的 TensorRT 引擎。外部代码、环境、权重和素材需另行取得。仓库只提供适配器。

| 工作目录内的路径 | 要求 |
| --- | --- |
| `repo/` | AvatarRT 源码 |
| `livetalking/` | 包含 `avatars/`、`utils/`、`registry.py` 的 LiveTalking 表情版本。需要 `DittoReal.set_tag`、`set_mix`、`tags.look_ramp` 和原生分批渲染接口 |
| `livetalking/data/avatars/<人物名>/` | `ditto.json` 的 `emotions` 含 `rest`、`ramp` 和八种标签的起始行。配套的 `full_imgs/`、`f_s/`、`x_s_info/` 和 `M_c2o.pkl` 须来自同一次注册 |
| `livetalking/data/idle_motion.npz` | 可选的待机动作 |
| `livetalking-env/bin/python` | 能运行上述 LiveTalking 快照的 Python 3.12 环境，另需 `aiohttp` 和 `soxr`。也可通过环境变量 `AVATARRT_AVATAR_PYTHON` 指定绝对路径 |
| `ditto-probe/` | 与该快照配套的 Ditto 代码，含 `core/atomic_components/cfg.py` |
| `ditto-weights/` | 下列配置、模型及本机 TensorRT 引擎 |

```text
ditto-weights/
├── ditto_cfg/v0.4_hubert_cfg_pytorch.pkl
├── ditto_pytorch/
│   ├── aux_models/hubert_streaming_fix_kv.onnx
│   └── models/stitch_network.pth
├── lmdm_v0.4_hubert_fp16_trt10.engine
├── warp_hybrid_engines/hyb_seg{A,B,C}.engine
└── warp_b5_engines/decoder_b5_fp16.engine
```

建议保留完整的 Ditto 模型目录。适配器将可能被外部加载器重写的配置复制到实例临时目录，只链接选中的人物。切换人物需停服、更改配置、重启，网页人物库会自动关闭。

实测环境使用 Python 3.12、PyTorch 2.9.1+cu126、TensorRT 10.13.3.9、onnxruntime-gpu 1.19.2、NumPy 1.26.4、OpenCV 4.10.0.84、aiohttp 3.14.5 和 soxr 1.1.0。部署前核对外部环境，普通 LiveTalking 发行版可能缺少表情接口。实测快照的 `avatars/ditto/session.py` SHA-256 为 `3fabd804de12cdeb261a082d963ae9710489785b2348f83e58dbd7c57cdd22db`。升级时重点复测原生批次、表情路径、HuBERT 特征和按行加载的显卡缓存。

## 启动与验证

在 12 GiB 的 RTX 3060 上，推荐先用 [VITS 中文 CPU 合成](deployment/linux-rtx3060.md#可选的-cpu-中文合成)和单会话。以下命令均从含 `repo/` 的工作目录执行。先确认显卡空闲。

```sh
cat > livetalking.env <<'EOF'
AVATARRT_INSTANCE=emotions
AVATARRT_BASE_PORT=19460
AVATARRT_AVATAR_BACKEND=livetalking
AVATARRT_LIVETALKING_AVATAR=morph_sfhq01f
AVATARRT_TTS_BACKEND=vits
AVATARRT_PLAYBACK_PROFILE=realtime
EOF

repo/scripts/rtx3060 --env-file livetalking.env doctor
repo/scripts/rtx3060 --env-file livetalking.env start
curl -fsS http://127.0.0.1:19460/ready
curl -fsS http://127.0.0.1:19460/api/capabilities
curl -fsS http://127.0.0.1:19463/health
```

`doctor` 检查文件、软件包和设备。启动时才加载模型、校验表情素材并预热。网关的 `emotions` 应有 8 项、`library` 应为 `false`。人物服务应报告 `backend=livetalking`、`device=cuda`、`decoder_batch=5` 和 `mix=set_mix`。远程使用时在客户端执行 `ssh -N -L 127.0.0.1:19460:127.0.0.1:19460 your-ssh-host`，然后打开[通话页](http://127.0.0.1:19460/)。结束时用同一份配置停服。

```sh
repo/scripts/rtx3060 --env-file livetalking.env stop
```

若单独启动网关，传入 `--avatar-emotions --no-library --avatar-input stream --buffer-ms 480` 和正确的 `--avatar-url`。只对支持表情协议的服务启用该开关。未开启时网页隐藏设置，网关拒绝携带表情的提问。

## 接口和时序

- [语音提问的表情序列](protocol.md#按句段设置表情)按下行 `text` 事件分配。当前和上一段的控制值通过 [人物接口](architecture.md#人物驱动服务接口) 的查询参数传递，适用于 `phrase`、`stream` 和 `pipeline`。表情控制不会加入朗读文本、对话历史或麦克风数据。
- 单表情调用原生 `set_tag`。强度 0 使用基准脸，非零强度由原生代码映射到该标签校准过的区间。示例素材每种表情有 16 级，不同强度可能落在同一行。单表情之间切换时保留上一段的目标位置。过渡沿用 LiveTalking 的默认 17 张画面，约 1.36 秒，可跨批次。切到混合时直接从原貌开始。普通混合在基准脸上组合标签与表情向量，支持预烘焙混合的新版渲染器可按素材中的 `mix:` 键走对应的渐变序列。每个句段重建音频和运动状态，打断会丢弃未播放帧。
- 送入网关的合成语音为 22,050 Hz 单声道 PCM16LE。人物进程连续重采样到 16 kHz 供 HuBERT 使用。网关仍将每 882 个原始采样与一帧画面配对，尾帧按实际采样数播放。
- 每批 10 行运动对应 400 ms，解码 5 张画面，每张发送两次。传输为 25 fps，独立画面更新速率为 12.5 fps。待机循环独立渲染，避免逐行播放人物的表情表。服务串行使用 GPU，建议先保持单会话。

准备一段 22,050 Hz 单声道的裸 PCM16LE 文件 `phrase.pcm`，可绕过语音识别单测混合表情。最后一行应为 `done`，帧数应为文件字节数除以 1764 后向上取整。

```sh
curl -fsS -H 'Content-Type: application/octet-stream' --data-binary @phrase.pcm \
  'http://127.0.0.1:19463/render?expression=%7B%22mix%22%3A%7B%22happy%22%3A0.5%2C%22surprise%22%3A0.3%2C%22neutral%22%3A0.2%7D%7D' \
  | tail -n 1
```

## 表情过渡回归

在 3060 上使用原快照的 `morph_sfhq01f` 和支持预烘焙混合的新版 `morph_sfhq01x` 分别渲染。满强度开心从基准行 0 逐行经过 65 至 80，重复时保持在 80。半强度开心切换为 0.7 强度悲伤会经行 0 到达 107。普通混合保持基准底图。新版的开心与惊讶各占一半时，预烘焙序列从行 0 走到 129 至 144，无需注册或清理临时表情向量。

## 3060 单机验证

在 RTX 3060 12 GiB 上使用上面的配置、本机 Chromium、预录中文问题和真实识别、对话、合成、人物服务。以下为 PR #8 合并时的验收记录（当时过渡设为 4 张画面），受语句长度和 GPU 负载影响。

| 项目 | 结果 |
| --- | --- |
| 5 轮提问 | 3 轮完整播放，语音插话和按钮各打断 1 轮，0 轮失败 |
| 2 次短问答 | 提交转写至首个音画包分别为 1075、936 ms，语音结束至可听输出约 2.27、2.09 秒 |
| 分段长回答 | 收到 194 帧，从开心切到惊讶。浏览器播放时钟未检测到音频调度断点 |
| 同一段 3.44 秒语音 | 8 个标签和 1 组混合各输出 86 帧，512×512。两种流式模式回传配对的 PCM 与输入逐字节一致 |
| 显存 | 四项服务运行时，整卡采样最高约 8830 MiB |

保持 Qwen3-TTS 也能完成通话。在 `stable`、Qwen3-TTS、480 ms 缓冲的一次长回答中，整卡显存约 11.3 GiB，观察到约 2.4 秒和 1.2 秒的两处调度断点。合成和运行模式均有变化，结果只用于选择部署配置。显卡还运行其他任务时应重新测量。
