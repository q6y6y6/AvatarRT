# WebRTC 语音通话示例

这个实验客户端把浏览器麦克风送到本机桥接进程，接收带声音的数字人视频。信令通道只处理呼叫、字幕、打断与播放确认。对话由网关转写的音频发起，不能提交文字问题。

## 在同一台电脑试用

先按[部署指南](../../docs/deployment/linux-rtx3060.md)启动支持二进制协议的 AvatarRT 网关。以下命令从仓库根目录执行，桥接进程用单独的 Python 3.12 环境。

```sh
python3.12 -m venv .venv-rtc
.venv-rtc/bin/python -m pip install -r examples/webrtc/requirements.txt
.venv-rtc/bin/python examples/webrtc/server.py --gateway-port 19380
```

使用独立网关默认端口 8765 时省略 `--gateway-port`。打开 [127.0.0.1:8766](http://127.0.0.1:8766/)，点击“接通”并授权麦克风。听到回答时可开口或按“打断”。挂断会停止麦克风。使用 Ctrl+C 退出进程。

## 边界与验证

- 仅支持单路、可信本机访问。页面须使用 `127.0.0.1`，不使用 STUN 或 TURN。HTTP 监听回环地址，ICE 媒体可能使用本机其他网卡的 UDP 端口。只转发信令端口不能保证跨机连通。远程使用优先选[内置网页](../../docs/studio.md)。
- 只接受一条双向音频和一条浏览器接收的视频。麦克风连续送入，包括自然静音。接通后连续 5 秒收不到输入会断开。网关忙碌时释放连接，稍后可重拨。
- 默认预缓冲 4 帧，按 20 ms 音频节拍驱动画面，浏览器播放时钟在末包后再推进 300 ms 才确认。接收端的抖动缓冲仍会造成偏差，不提供精确到采样的播放确认。该示例不含人物管理、录制、按住说话和主网页的附加回声过滤。
- 运行 `.venv-rtc/bin/python -m unittest discover -s examples/webrtc -v` 检查帧尾、过期打断、权限来源及协商取消。这些测试无需模型。
