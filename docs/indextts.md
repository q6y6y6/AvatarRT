# IndexTTS 2.5 LoRA 中文音色

已有 [3060 工作目录](deployment/linux-rtx3060.md)时，可用此后端替换 Qwen3-TTS。默认音色为 AISHELL-3 的 SSB0005。一次启动加载一份基座、epoch 008 LoRA 和固定参考录音，预热通过后才开放端口。不会合并权重或重新训练。

## 接入现有实验目录

在含有 `repo/`、`env/`、`models/`、`assets/` 的工作目录执行。首次使用时创建下列链接。实验目录包含可执行 Python 代码，只链接组内可信副本。

```bash
ln -s "$HOME/projects/indextts25-lora-lab" indextts-lab
ln -s "$HOME/envs/indextts25-lora-train" indextts-env
indextts-env/bin/python -m pip install --target indextts-http 'aiohttp>=3.11,<4'
```

服务器离线时，在联网设备执行下列命令，把生成的 indexwheels 目录复制到工作目录。

```bash
python3 -m pip download --only-binary=:all: --python-version 311 --platform manylinux2014_x86_64 \
  -d indexwheels 'aiohttp>=3.11,<4'
```

在服务器用 `indextts-env/bin/python -m pip install --target indextts-http --no-index --find-links=indexwheels aiohttp` 代替联网安装。启动器仅对语音进程设置此依赖路径。保持原有 Python 3.11、Torch 2.8、Transformers 4.52.1、PEFT 0.15.2 组合。网关继续使用 Python 3.12。

保留实验目录的以下内容及其相对位置。仓库和通用模型下载脚本不分发实验代码、LoRA 或录音。

- `runtime/` 含原生 indextts、checkpoints、分词文件及 hf_cache。首次启动可能需要构建文本规范化缓存。
- `fixed_v1/lora_model.py` 和 `fixed_v1/text_alignment.py` 提供适配器注入和校验。
- `results/SSB0005_lora_run001/checkpoints/epoch_008/adapter/` 含 adapter_config.json 和 adapter_model.safetensors。
- `data/aishell3_SSB0005/train/wav/SSB0005/SSB00050010.wav` 为固定参考。

## 启动与检查

切换前先用原配置停止原实例。使用没有旧音色或 PCM 覆盖项的终端。

```bash
export AVATARRT_TTS_BACKEND=indextts
export AVATARRT_PLAYBACK_PROFILE=stable
bash repo/scripts/rtx3060 doctor
bash repo/scripts/rtx3060 start
curl -fsS http://127.0.0.1:19382/health
curl -fsS http://127.0.0.1:19382/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"model":"IndexTTS-2.5","voice":"SSB0005_v1","input":"你好。","response_format":"wav","stream":false}' \
  -o /tmp/avatarrt-index-demo.wav
```

默认网关在 19380，语音端口为基准端口加二。完成后用相同配置执行 `bash repo/scripts/rtx3060 stop`。若只启动语音服务，从 repo 目录执行：

```bash
PYTHONPATH="$PWD/../indextts-http" ../indextts-env/bin/python -m avatarrt.adapters.tts.indextts.worker \
  --model-dir ../indextts-lab --port 19382
```

网关参数为 `--tts-url http://127.0.0.1:19382/v1/audio/speech --tts-model IndexTTS-2.5 --tts-voice SSB0005_v1 --tts-format wav`。

## 运行边界

- 只接受固定音色、中文、每次 1–512 字符。串行合成完整的 22,050 Hz 单声道 PCM16 WAV。网关解析 WAV 后按 40 ms 分块。请求超时 45 秒，音频上限 60 秒，建议简短回复。
- 打断可丢弃旧回复和取消排队请求。已经进入原生 infer 的计算会运行至结束，下一句需要等待。未开启 QwenEmotion，也未将人物表情转换为语音情绪。
- RTX 3060 12 GiB 上使用 stable、单会话、Qwen3-1.7B、Wav2Lip 和此后端完成 Chromium 通话。录音提问“三加五等于多少”，合成“三加五等于八”用时 4.69 秒，音频 2.87 秒，收到 played。单次结果说明合成慢于实时播放。未验证与 Ditto 或 LiveTalking 同卡共存。
