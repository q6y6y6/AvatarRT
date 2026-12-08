const SOFT_BUFFER_LIMIT = 16 * 1024;
const statuses = {
  listening: "正在监听，请说话",
  speaking: "正在收音",
  recognizing: "正在识别",
  transcript: "正在监听，请继续说话",
};

export function setupMicrophone(ws, getAudio, onVoiceEvent) {
  const panel = document.getElementById("microphone");
  const button = document.getElementById("mic-toggle");
  const status = document.getElementById("mic-status");
  let current = null;
  let sequence = 0;

  function stop(message = "麦克风已关闭") {
    if (current) {
      const {id, stream, source, worklet, playback, announced} = current;
      current = null;
      if (worklet) {
        worklet.port.onmessage = null;
        worklet.disconnect();
        playback?.disconnect(worklet);
      }
      source?.disconnect();
      stream?.getTracks().forEach(track => track.stop());
      if (announced && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({type: "voice_stop", capture: id}));
      }
    }
    button.textContent = "开启麦克风";
    button.setAttribute("aria-pressed", "false");
    status.textContent = message;
  }

  async function start() {
    if (ws.readyState !== WebSocket.OPEN) return;
    const capture = {id: ++sequence};
    current = capture;
    button.textContent = "关闭麦克风";
    button.setAttribute("aria-pressed", "true");
    status.textContent = "正在请求麦克风权限";
    try {
      const {context, playback} = getAudio();
      await context.resume();
      if (current !== capture) return;
      const stream = await navigator.mediaDevices.getUserMedia({audio: {
        channelCount: 1, echoCancellation: true, noiseSuppression: true,
      }});
      if (current !== capture) {
        stream.getTracks().forEach(track => track.stop());
        return;
      }
      capture.stream = stream;
      for (const track of stream.getAudioTracks()) {
        track.addEventListener("ended", () => {
          if (current === capture) stop("麦克风已断开");
        });
      }
      await context.audioWorklet.addModule("/assets/mic-pcm.js");
      if (current !== capture) return;
      capture.source = context.createMediaStreamSource(stream);
      capture.worklet = new AudioWorkletNode(context, "mic-pcm", {
        numberOfInputs: 2,
        outputChannelCount: [1],
        channelCount: 1,
        channelCountMode: "explicit",
      });
      capture.worklet.port.onmessage = ({data}) => {
        if (current !== capture || ws.readyState !== WebSocket.OPEN) return;
        if (ws.bufferedAmount >= SOFT_BUFFER_LIMIT) {
          stop("音频发送积压，请重新开启麦克风");
          return;
        }
        ws.send(data);
      };
      ws.send(JSON.stringify({type: "voice_start", capture: capture.id}));
      capture.announced = true;
      capture.source.connect(capture.worklet);
      playback.connect(capture.worklet, 0, 1);
      capture.playback = playback;
      // The worklet writes only PCM messages and leaves its playback output silent.
      capture.worklet.connect(context.destination);
    } catch (error) {
      if (current !== capture) return;
      stop(error.name === "NotAllowedError"
        ? "麦克风权限未授予，可以重试或使用文字"
        : "麦克风启动失败，可以重试或使用文字");
    }
  }

  button.onclick = () => current ? stop() : void start();
  ws.addEventListener("close", () => {
    stop("连接已断开");
    button.disabled = true;
  });
  window.addEventListener("pagehide", () => stop());

  return message => {
    if (message.type === "voice_available") {
      panel.hidden = false;
      return true;
    }
    if (message.type !== "voice") return false;
    if (current?.id === message.capture) {
      status.textContent = message.state === "error" ? message.text : statuses[message.state];
      onVoiceEvent(message);
    }
    return true;
  };
}
