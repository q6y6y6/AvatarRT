import { watchHold } from "./hold-gesture.js";

// A busy page can deliver many 32 ms worklet packets before WebSocket reports a drain.
const SOFT_BUFFER_LIMIT = 16 * 1024;
const HARD_BUFFER_LIMIT = 32 * 1024;
const DRAIN_GRACE_MS = 128;
const MAX_UNACKED_FRAMES = 96; // 3.072 s of sent audio, independent of mute or suspension.
const statuses = {
  listening: "正在监听，请说话",
  speaking: "正在收音",
  recognizing: "正在识别",
  transcript: "正在监听，请继续说话",
};
const holdHint = "按住说话，松开发送";
const noHold = "本次连接不支持按住说话，点击可改用自由对话";
const denied = "请在地址栏的站点设置中允许麦克风，然后重新开启";
const deviceHelp = "开启后可查看设备名称。切换设备会关闭麦克风。";
const failures = {
  NotAllowedError: denied,
  SecurityError: denied,
  NotFoundError: "没有找到麦克风，请连接设备后重试",
  NotReadableError: "无法读取麦克风，请检查其他应用是否正在占用",
  OverconstrainedError: "所选设备不可用，请在“设备与播放”中更换麦克风",
};

export function inputLevel(data) {
  const frame = new DataView(data);
  let power = 0;
  for (let i = 0; i < frame.byteLength; i += 2) power += frame.getInt16(i, true) ** 2;
  return Math.max(-60, 10 * Math.log10(power / (frame.byteLength / 2) / 32768 ** 2));
}

function inputIssue() {
  if (!isSecureContext) return "麦克风需要 HTTPS 或 localhost，请检查访问地址";
  if (document.featurePolicy?.allowsFeature?.("microphone") === false) {
    return "页面策略禁止使用麦克风，请联系管理员";
  }
  if (!navigator.mediaDevices?.getUserMedia || !globalThis.AudioWorkletNode) {
    return "当前浏览器不支持实时收音，请换用新版浏览器";
  }
  return "";
}

export function setupMicrophone({checkCall, openCall}, getAudio, onVoiceEvent, onMissingReceipts) {
  const button = document.getElementById("mic-toggle");
  const status = document.getElementById("mic-status");
  const label = document.getElementById("mic-label");
  const icon = document.getElementById("mic-icon");
  const meter = document.getElementById("mic-meter");
  const device = document.getElementById("mic-device");
  const check = document.getElementById("mic-check");
  const settings = document.getElementById("settings");
  const hold = document.getElementById("hold-to-talk");
  const holdSetting = document.getElementById("hold-setting");
  const pauseSetting = document.getElementById("pause-setting");
  const pause = document.getElementById("voice-pause");
  const pauseHelp = document.getElementById("pause-help");
  const events = new AbortController();
  button.setAttribute("aria-describedby", "mic-status");
  let ws;
  let deviceScan = 0;
  let current = null;
  let sequence = 0;
  let holdSupported = false;
  let pauseSupported = false;
  let submitted = 0;
  let heldPointer = false;

  function resetDevices() {
    device.replaceChildren(new Option("系统默认麦克风", ""));
  }

  function updatePause() {
    pauseSetting.hidden = !pauseSupported || hold.checked;
    pause.disabled = !!current;
    pauseHelp.textContent = current
      ? "关闭麦克风后可调整句尾等待。"
      : "快速可能提前分句，宽松适合长停顿。实际等待因模型而异。";
  }

  async function enable(supported, allowHold = false, pauses) {
    const issue = supported ? inputIssue() : "此服务未启用语音输入，请检查部署配置";
    holdSupported = allowHold && !issue;
    holdSetting.hidden = !holdSupported;
    pauseSupported = !issue && Array.isArray(pauses) && [390, 550, 870].every(ms => pauses.includes(ms));
    updatePause();
    device.disabled = button.disabled = !!issue;
    if (issue) {
      status.textContent = check.textContent = issue;
      return;
    }
    if (hold.checked) stop(holdSupported ? holdHint : noHold);
    else status.textContent = "开启麦克风并授权后接通";
    check.textContent = deviceHelp;
    // Browsers without a microphone permission query can still request it on click.
    const permission = await navigator.permissions?.query({name: "microphone"}).catch(() => null);
    if (!permission || button.disabled || events.signal.aborted) return;
    function updatePermission() {
      device.disabled = permission.state === "denied";
      check.textContent = device.disabled ? denied : deviceHelp;
      if (permission.state !== "granted") {
        deviceScan++;
        resetDevices();
        if (device.disabled || current?.stream) stop(denied);
      } else if (settings.open) {
        void refreshDevices();
      }
      if (!device.disabled && status.textContent === denied) {
        status.textContent = hold.checked ? (holdSupported ? holdHint : noHold) : "请点击“开启麦克风”继续通话";
      }
    }
    permission.addEventListener("change", updatePermission, {signal: events.signal});
    updatePermission();
  }

  async function refreshDevices() {
    if (device.disabled || !navigator.mediaDevices?.enumerateDevices) return;
    const scan = ++deviceScan;
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      if (events.signal.aborted || scan !== deviceScan) return;
      const inputs = devices.filter(item => item.kind === "audioinput" && item.deviceId && item.deviceId !== "default");
      const selected = device.value;
      resetDevices();
      inputs.forEach((item, i) => device.add(new Option(item.label || "麦克风 " + (i + 1), item.deviceId)));
      if (inputs.some(item => item.deviceId === selected)) device.value = selected;
      check.textContent = inputs.length ? "切换设备会关闭麦克风，请重新开启。" : "允许麦克风权限后可查看可用设备。";
    } catch {
      if (!events.signal.aborted && scan === deviceScan) {
        check.textContent = "无法读取设备列表，请检查浏览器的麦克风权限。";
      }
    }
  }

  function disconnectInput(capture) {
    capture.events.abort();
    capture.source?.disconnect();
    capture.stream?.getTracks().forEach(track => track.stop());
    capture.source = capture.stream = null;
  }

  function showInactive(text, message) {
    label.textContent = text;
    icon.setAttribute("href", "#mic-off");
    button.setAttribute("aria-pressed", "false");
    meter.value = -60;
    status.textContent = message;
  }

  function finishCapture() {
    if (!current) return;
    const {id, worklet, monitor, announced, flushTimer, confirm} = current;
    clearTimeout(flushTimer);
    disconnectInput(current);
    current = null;
    if (worklet) {
      worklet.port.onmessage = worklet.onprocessorerror = null;
      // Disconnecting a node alone keeps its processor running in the shared audio context.
      worklet.port.postMessage("stop");
      worklet.port.close();
      worklet.disconnect();
      monitor?.disconnect(worklet);
    }
    if (announced && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({type: "voice_stop", capture: id}));
    }
    if (confirm) ws = null;
  }

  function stop(message = hold.checked ? holdHint : "麦克风已关闭") {
    finishCapture();
    updatePause();
    const idle = holdSupported ? "按住说话" : "改用自由对话";
    showInactive(hold.checked ? idle : "开启麦克风", message);
  }

  function release(capture) {
    if (!capture.ready) {
      stop("尚未就绪，请重新按住直到显示“请说话”");
      return;
    }
    disconnectInput(capture);
    showInactive("发送中", "正在发送语音");
    capture.flushTimer = setTimeout(() => stop("语音发送失败，请重新按住说话"), 1500);
    capture.worklet.port.postMessage("flush");
  }

  function commit(capture) {
    submitted = capture.id;
    capture.announced = false;
    finishCapture();
    showInactive("识别中", "正在识别，请稍候");
    ws.send(JSON.stringify({type: "voice_commit", capture: submitted}));
  }

  function keepCall(capture) {
    capture.confirm?.();
    capture.confirm = null;
  }

  function readyToSpeak(capture) {
    if (!capture.listening || !capture.sent || capture.ready) return;
    keepCall(capture);
    capture.ready = true;
    label.textContent = "松开发送";
    showStatus(capture, "请说话，松开发送");
  }

  function showStatus(capture, message = capture.message) {
    if (current !== capture) return;
    capture.message = message;
    const paused = capture.context.state !== "running";
    if (capture.hold && (paused || capture.track.muted)) {
      stop("收音暂停，本段已取消");
      return;
    }
    if (paused || capture.track.muted) meter.value = -60;
    if (paused) status.textContent = "收音暂停，请点击“恢复音频”";
    else if (capture.track.muted) status.textContent = "系统已暂停收音，请检查麦克风";
    else status.textContent = message;
  }

  function sendFrame(capture, data) {
    if (current !== capture || ws.readyState !== WebSocket.OPEN) return;
    if (data === "flushed") {
      if (capture.flushTimer) commit(capture);
      return;
    }
    if (!capture.flushTimer && (capture.context.state !== "running" || capture.track.muted)) return;
    const queued = ws.bufferedAmount;
    if (queued >= SOFT_BUFFER_LIMIT) {
      const now = performance.now();
      capture.backlogSince ??= now;
      if (queued + data.byteLength > HARD_BUFFER_LIMIT || now - capture.backlogSince >= DRAIN_GRACE_MS) {
        stop("音频发送积压，请检查网络或设备负载后重新开启麦克风");
        return;
      }
    } else {
      capture.backlogSince = undefined;
    }
    ws.send(data);
    capture.sent++;
    if (onMissingReceipts && capture.sent - capture.acknowledged >= MAX_UNACKED_FRAMES) {
      onMissingReceipts();
      return;
    }
    if (!capture.flushTimer) {
      meter.value = inputLevel(data);
      if (capture.hold && capture.sent === 1) readyToSpeak(capture);
    }
  }

  async function start(press) {
    if (current || submitted || button.disabled || (ws && ws.readyState !== WebSocket.OPEN)) return;
    if (ws?.bufferedAmount >= SOFT_BUFFER_LIMIT) {
      status.textContent = "音频仍在发送，请稍后重新开启麦克风";
      return;
    }
    const capture = {id: ++sequence, hold: !!press, events: new AbortController(), sent: 0, acknowledged: 0};
    current = capture;
    const pauseMs = Number(pause.value);
    updatePause();
    label.textContent = press ? "准备中" : "取消开启";
    status.textContent = "正在准备收音";
    try {
      const {signal} = capture.events;
      if (press) watchHold(button, press, signal, () => release(capture), () => stop("已取消本段语音"));
      const {context, monitor} = getAudio(signal);
      await Promise.all([
        context.resume(), context.audioWorklet.addModule("assets/mic-pcm.js"), !ws && checkCall(signal),
      ]);
      if (current !== capture) return;
      status.textContent = "正在请求麦克风权限";
      const audio = {channelCount: 1, echoCancellation: true, noiseSuppression: true};
      if (device.value) audio.deviceId = {exact: device.value};
      const stream = await navigator.mediaDevices.getUserMedia({audio});
      if (current !== capture) {
        stream.getTracks().forEach(track => track.stop());
        return;
      }
      capture.stream = stream;
      capture.context = context;
      capture.track = stream.getAudioTracks()[0];
      context.addEventListener("statechange", () => showStatus(capture), {signal});
      capture.track.addEventListener("mute", () => showStatus(capture), {signal});
      capture.track.addEventListener("unmute", () => showStatus(capture), {signal});
      capture.track.addEventListener("ended", () => {
        if (current === capture) stop("麦克风已断开，请连接设备后重新开启");
      }, {signal});
      if (!ws) {
        showStatus(capture, "正在接通，请稍候");
        if (signal.aborted) return;
        const call = await openCall(signal);
        if (current !== capture) return;
        ws = call.socket;
        capture.confirm = call.confirm;
      }
      capture.source = context.createMediaStreamSource(stream);
      capture.worklet = new AudioWorkletNode(context, "mic-pcm", {
        numberOfInputs: 2, outputChannelCount: [1], channelCount: 1, channelCountMode: "explicit",
      });
      capture.worklet.onprocessorerror = () => {
        if (current === capture) stop("收音中断，请重新开启麦克风");
      };
      capture.worklet.port.onmessage = ({data}) => sendFrame(capture, data);
      const announcement = {type: "voice_start", capture: capture.id};
      if (onMissingReceipts) announcement.ack = true;
      if (capture.hold) announcement.hold = true;
      else if (pauseSupported && [390, 870].includes(pauseMs)) announcement.pause_ms = pauseMs;
      ws.send(JSON.stringify(announcement));
      capture.announced = true;
      capture.source.connect(capture.worklet);
      monitor.connect(capture.worklet, 0, 1);
      capture.monitor = monitor;
      // The worklet writes only PCM messages and leaves its playback output silent.
      capture.worklet.connect(context.destination);
      if (!press) {
        keepCall(capture);
        label.textContent = "关闭麦克风";
      }
      icon.setAttribute("href", "#mic");
      button.setAttribute("aria-pressed", "true");
      showStatus(capture, "正在连接语音服务");
    } catch (error) {
      if (current === capture) stop(failures[error.name] || "麦克风启动失败，请重新开启");
    }
  }

  hold.onchange = () => {
    if (submitted) updatePause();
    else stop(device.disabled ? denied : undefined);
  };
  button.onclick = event => {
    // The click after a hold can arrive after the user has already switched modes.
    if (heldPointer && event.detail) return;
    if (hold.checked) {
      if (!holdSupported) {
        hold.checked = false;
        stop("已切换自由对话，请点击“开启麦克风”");
      }
      return;
    }
    if (current) stop();
    else void start();
  };
  button.onpointerdown = event => {
    if (event.button !== 0 || !event.isPrimary) return;
    heldPointer = hold.checked && holdSupported;
    if (!heldPointer) return;
    event.preventDefault();
    void start(event);
  };
  button.onkeydown = event => {
    if (![" ", "Enter"].includes(event.key)) return;
    if (event.repeat) return event.preventDefault();
    if (!hold.checked || !holdSupported) return;
    event.preventDefault();
    void start(event);
  };
  button.oncontextmenu = event => {
    if (hold.checked) event.preventDefault();
  };
  device.onchange = () => {
    if (current) stop(hold.checked ? "已切换设备，请重新按住说话" : "已切换设备，请重新开启麦克风");
  };
  navigator.mediaDevices?.addEventListener("devicechange", () => {
    if (settings.open) void refreshDevices();
  }, {signal: events.signal});

  function handleMessage(message) {
    if (message.type !== "voice" && message.type !== "voice_ack") return false;
    if (message.type === "voice" && submitted && message.capture === submitted) {
      if (message.state === "transcript" || message.state === "error") {
        submitted = 0;
        stop(message.state === "error" ? message.text : undefined);
        if (message.state === "transcript") onVoiceEvent(message);
      }
      return true;
    }
    if (!current?.announced || current.id !== message.capture) return true;
    if (message.type === "voice_ack") {
      const {frames} = message;
      if (onMissingReceipts && Number.isSafeInteger(frames) && frames > current.acknowledged && frames <= current.sent) {
        current.acknowledged = frames;
      }
      return true;
    }
    if (message.state === "error" && message.stopped === true) {
      current.announced = false;
      stop(message.text);
      return true;
    }
    if (current.hold) {
      if (message.state === "listening" || message.state === "speaking") {
        current.listening = true;
        readyToSpeak(current);
      }
      return true;
    }
    showStatus(current, message.state === "error" ? message.text : statuses[message.state]);
    onVoiceEvent(message);
    return true;
  }

  function close() {
    events.abort();
    submitted = 0;
    holdSetting.hidden = true;
    pauseSupported = false;
    stop("麦克风已关闭");
    resetDevices();
    device.disabled = true;
    check.textContent = "接通后可选择麦克风。";
  }

  function inputState() {
    if (!current?.stream) return "off";
    return current.track.muted || current.context.state !== "running" ? "paused" : "on";
  }

  function mute() {
    if (current?.stream) stop(current.hold ? "已取消本段语音" : undefined);
  }

  return {enable, close, refreshDevices, handleMessage, inputState, mute};
}
