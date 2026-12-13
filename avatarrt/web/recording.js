const LIMIT_SECONDS = 300;
const LIMIT_BYTES = 96 * 1024 * 1024;

export function recordOutput(canvas, {context, playback}, onTime, onComplete) {
  const stream = canvas.captureStream(25);
  const chunks = [];
  let recorder, output, timer, failed = false, size = 0;

  function release() {
    clearInterval(timer);
    if (output) playback.disconnect(output);
    for (const track of stream.getTracks()) track.stop();
  }

  function stop() {
    if (recorder.state !== "inactive") recorder.stop();
  }

  try {
    // Capture only the avatar playback bus. The microphone never joins this stream.
    const destination = context.createMediaStreamDestination();
    stream.addTrack(destination.stream.getAudioTracks()[0]);
    recorder = new MediaRecorder(stream, {videoBitsPerSecond: 2000000});
    playback.connect(destination);
    output = destination;
    recorder.ondataavailable = ({data}) => {
      if (!data.size) return;
      chunks.push(data);
      size += data.size;
      if (size >= LIMIT_BYTES) stop();
    };
    recorder.onerror = () => { failed = true; };
    recorder.onstop = () => {
      release();
      const type = recorder.mimeType || chunks[0]?.type;
      onComplete(failed || !size ? null : new Blob(chunks, {type}));
    };
    recorder.start(1000);
    const start = performance.now();
    timer = setInterval(() => {
      const seconds = Math.floor((performance.now() - start) / 1000);
      onTime(seconds);
      if (seconds >= LIMIT_SECONDS) stop();
    }, 1000);
  } catch (error) {
    release();
    throw error;
  }
  return stop;
}

export function setupRecording(canvas, getAudio) {
  const button = document.getElementById("record");
  const label = document.getElementById("record-label");
  const notice = document.getElementById("record-status");
  const link = document.getElementById("download-recording");
  const supported = globalThis.MediaRecorder && canvas.captureStream &&
    globalThis.AudioContext?.prototype.createMediaStreamDestination;
  if (!supported) document.getElementById("record-help").textContent = "当前浏览器不支持录制音画。";
  let closed = false, saved = false, stop;

  function time(seconds) {
    label.textContent = Math.floor(seconds / 60) + ":" + String(seconds % 60).padStart(2, "0");
  }

  function finish(blob) {
    stop = null;
    button.disabled = closed;
    button.setAttribute("aria-pressed", "false");
    button.setAttribute("aria-label", "开始录制");
    button.title = "录制数字人画面与声音，不含麦克风";
    label.textContent = "录制";
    if (!blob) {
      notice.textContent = "录制失败，请重试";
      return;
    }
    notice.textContent = "";
    if (link.href) URL.revokeObjectURL(link.href);
    link.href = URL.createObjectURL(blob);
    link.download = "AvatarRT-" + Date.now() + (blob.type.includes("mp4") ? ".mp4" : ".webm");
    link.hidden = false;
    saved = false;
  }

  link.onclick = () => { saved = true; };
  button.onclick = async () => {
    if (stop) {
      button.disabled = true;
      stop();
      return;
    }
    if (!link.hidden && !saved && !confirm("上次录制的视频尚未下载，继续将替换它。")) return;
    button.disabled = true;
    notice.textContent = "";
    try {
      const audio = getAudio();
      if (audio.context.state !== "running") await audio.context.resume();
      if (closed || audio.context.state === "closed") return;
      stop = recordOutput(canvas, audio, time, finish);
      button.setAttribute("aria-pressed", "true");
      button.setAttribute("aria-label", "停止录制");
      button.title = "停止录制";
      time(0);
    } catch {
      notice.textContent = "浏览器无法录制音画";
    } finally {
      button.disabled = closed;
    }
  };

  return {
    enable() {
      if (closed) button.disabled = Boolean(stop);
      closed = false;
      button.hidden = !supported;
    },
    close() {
      closed = button.disabled = button.hidden = true;
      stop?.();
    },
  };
}
