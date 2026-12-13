const $ = id => document.getElementById(id);
const video = $("remote");
let current;

function status(text, error = false) {
  $("status").textContent = text;
  $("status").toggleAttribute("data-error", error);
}

function closeCall(call, message = "已挂断", error = false) {
  if (!call || call !== current) return;
  current = null;
  clearTimeout(call.timeout);
  clearInterval(call.timer);
  call.stream?.getTracks().forEach(track => track.stop());
  call.pc?.close();
  call.ws?.close();
  video.onpause = video.onplaying = null;
  $("resume").onclick = $("interrupt").onclick = null;
  video.srcObject = null;
  video.load();
  $("mic").textContent = "麦克风关闭";
  delete $("mic").dataset.state;
  $("line").textContent = "";
  $("resume").hidden = $("leave").disabled = $("interrupt").disabled = true;
  $("join").disabled = false;
  status(message, error);
}

async function connect(call) {
  const valid = () => current === call;
  const fail = message => closeCall(call, message, true);
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: true, channelCount: 1 },
  });
  if (!valid()) return stream.getTracks().forEach(track => track.stop());
  call.stream = stream;
  const mic = stream.getAudioTracks()[0];
  mic.onended = () => fail("麦克风已断开，请检查设备后重新接通");
  function updateMic() {
    if (!valid()) return;
    $("mic").dataset.state = mic.muted ? "paused" : "live";
    $("mic").textContent = mic.muted ? "收音暂停" : "麦克风开启";
  }
  mic.onmute = mic.onunmute = updateMic;
  updateMic();
  status("正在接通");
  call.timeout = setTimeout(() => fail("接通超时，请重试"), 16000);

  const pc = call.pc = new RTCPeerConnection({ iceServers: [] });
  pc.addTrack(mic, stream);
  pc.addTransceiver("video", { direction: "recvonly" });
  const incoming = new MediaStream();
  pc.ontrack = ({ track }) => {
    incoming.addTrack(track);
    track.onended = () => fail("音视频已中断，请重新接通");
  };
  pc.onconnectionstatechange = () => {
    if (["failed", "closed", "disconnected"].includes(pc.connectionState)) {
      fail("连接已中断，请重新接通");
    }
  };

  const send = data => {
    if (valid() && call.ws.readyState === WebSocket.OPEN) call.ws.send(JSON.stringify(data));
  };
  let listening = false, turn = 0;
  let answering = false, endAt = null, played = false;
  function finish() {
    clearInterval(call.timer);
    answering = played = false;
    endAt = null;
    $("interrupt").disabled = true;
  }
  function interrupt() {
    if (!valid() || !answering) return;
    finish();
    send({ type: "interrupt", turn });
    $("line").textContent = "";
    status("正在监听");
  }
  $("interrupt").onclick = interrupt;

  function paused() {
    if (!valid() || !video.paused) return;
    interrupt();
    $("resume").hidden = false;
    status("播放已暂停，请恢复播放");
  }
  function play() {
    video.play().catch(error => {
      if (error.name === "NotAllowedError" || error.name === "AbortError") paused();
      else fail("无法播放，请重新接通");
    });
  }

  // Both tracks must be playing before listening. Wall time cannot prove playout.
  const live = track => track?.readyState === "live" && track.enabled && !track.muted;
  function progress() {
    if (!valid() || !live(mic) || !live(incoming.getAudioTracks()[0]) ||
        !live(incoming.getVideoTracks()[0]) || video.paused || video.readyState < 2 ||
        !video.videoWidth || video.currentTime <= 0) return;
    if (!listening) {
      listening = true;
      send({ type: "listen" });
    } else if (endAt !== null && video.currentTime >= endAt) {
      send({ type: "played", turn });
      played = true;
    } else return;
    clearInterval(call.timer);
  }

  async function receive(data) {
    if (!valid()) return;
    const msg = JSON.parse(data);
    if (msg.type === "problem") return fail(msg.message);
    if (msg.type === "answer") {
      if (pc.remoteDescription) return;
      await pc.setRemoteDescription(msg);
      if (!valid()) return;
      video.srcObject = incoming;
      video.onpause = paused;
      video.onplaying = () => {
        if (!$("resume").hidden) status(listening ? "正在监听" : "正在接通");
        $("resume").hidden = true;
      };
      $("resume").onclick = play;
      play();
      call.timer = setInterval(progress, 50);
    } else if (msg.type === "voice") {
      if (msg.stopped) return fail(msg.text);
      if (msg.state === "listening") clearTimeout(call.timeout);
      if (msg.state === "speaking" || msg.state === "transcript") {
        finish();
        $("line").textContent = msg.text || "";
      }
      const labels = { listening: "正在监听", speaking: "正在听你说", recognizing: "正在识别", transcript: "正在思考" };
      status(labels[msg.state] || msg.text, msg.state === "error");
    } else if (msg.type === "text") {
      if (msg.turn < turn || (msg.turn === turn && (!answering || endAt !== null))) return;
      if (msg.turn !== turn) finish();
      turn = msg.turn;
      answering = true;
      $("interrupt").disabled = false;
      $("line").textContent = msg.text;
      status("正在回答");
      if (video.paused) paused();
    } else if (msg.type === "tail" && answering && msg.turn === turn && endAt === null) {
      endAt = video.currentTime + 0.30;
      call.timer = setInterval(progress, 50);
    } else if (msg.type === "confirmed" && msg.turn === turn && played) {
      finish();
      status("正在监听");
    } else if (msg.type === "error" && msg.turn >= turn) {
      turn = msg.turn;
      finish();
      status(msg.text, true);
    }
  }

  await pc.setLocalDescription(await pc.createOffer());
  function signal() {
    if (!valid() || call.ws || pc.iceGatheringState !== "complete") return;
    const url = new URL("call", location.href);
    url.protocol = location.protocol === "https:" ? "wss:" : "ws:";
    const ws = call.ws = new WebSocket(url);
    ws.onopen = () => send(pc.localDescription);
    ws.onclose = event => fail(event.code === 1013 ? "通话名额已满，请稍后重试" : "通话已断开，请重新接通");
    ws.onmessage = event => receive(event.data).catch(() => fail("通话异常，请重新接通"));
  }
  pc.onicegatheringstatechange = signal;
  signal();
}

$("join").onclick = () => {
  if (!navigator.mediaDevices?.getUserMedia || !window.RTCPeerConnection) {
    return status("无法使用麦克风，请用支持语音通话的浏览器打开安全页面", true);
  }
  const call = current = {};
  $("join").disabled = true;
  $("leave").disabled = false;
  status("等待麦克风授权");
  connect(call).catch(error => {
    const reasons = {
      NotAllowedError: "请在浏览器中允许使用麦克风，再点接通",
      NotFoundError: "未找到麦克风，请连接设备后重试",
      NotReadableError: "麦克风不可用，请检查设备是否被占用",
    };
    closeCall(call, reasons[error.name] || "接通失败，请重试", true);
  });
};
$("leave").onclick = () => closeCall(current);
addEventListener("pagehide", () => closeCall(current));
