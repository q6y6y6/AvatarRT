import { PlaybackSchedule } from "./playback-schedule.js";
import { IdleLoop } from "./idle-loop.js";
import { setupMicrophone } from "./microphone.js";

const $ = id => document.getElementById(id);
const ws = new WebSocket(location.origin.replace(/^http/, "ws") + "/ws?portrait=1");
const schedule = new PlaybackSchedule(Number(new URLSearchParams(location.search).get("buffer_ms")));
const canvas = $("avatar-frame");
const picture = canvas.getContext("2d");
const idle = new IdleLoop(unavailable => { $("poster-error").hidden = !unavailable; });
const transition = document.createElement("canvas");
let mode, transitionAt;
let callClosed = false;
let waitingForPortrait = false;
let audio, playback, active = 0, sequence = 0;
let ended = false, response;
let decoding = Promise.resolve(), displayedFrame;
const playing = new Map();
const buffered = [];
let bufferedSeconds = 0;
let outputTimer, bufferTimer;

function draw(frame) {
  if (canvas.width !== frame.width) canvas.width = frame.width;
  if (canvas.height !== frame.height) canvas.height = frame.height;
  picture.drawImage(frame, 0, 0);
}

// A short dissolve covers the mouth change and any pose drift during network buffering.
function present(frame, nextMode) {
  const now = performance.now();
  if (mode && mode !== nextMode) {
    transition.width = canvas.width;
    transition.height = canvas.height;
    transition.getContext("2d").drawImage(canvas, 0, 0);
    transitionAt = now;
  }
  mode = nextMode;
  draw(frame);
  const opacity = transitionAt === undefined ? 0 : 1 - (now - transitionAt) / 100;
  if (opacity > 0) {
    picture.globalAlpha = opacity;
    picture.drawImage(transition, 0, 0, canvas.width, canvas.height);
    picture.globalAlpha = 1;
  } else {
    transitionAt = undefined;
  }
  $("poster-error").hidden = true;
}

function getAudio() {
  if (!audio) {
    audio = new AudioContext();
    playback = audio.createGain();
    playback.connect(audio.destination);
  }
  return {context: audio, playback};
}

function reset(status) {
  active = 0;
  clearTimeout(bufferTimer);
  clearTimeout(outputTimer);
  for (const [source, frame] of playing) {
    source.stop();
    frame.bitmap.close();
  }
  playing.clear();
  for (const frame of buffered) frame.bitmap.close();
  buffered.length = 0;
  bufferedSeconds = 0;
  ended = false;
  schedule.reset();
  decoding = Promise.resolve();
  displayedFrame = undefined;
  $("status").textContent = status;
}

function finish() {
  if (active && ended && !playing.size && !buffered.length) {
    ws.send(JSON.stringify({type: "played", turn: active}));
    reset("就绪");
  }
}

function addLine(role, text) {
  const line = document.createElement("p");
  const name = document.createElement("b");
  name.textContent = role;
  const content = document.createTextNode(text);
  line.append(name, content);
  $("conversation").append(line);
  $("conversation").scrollTop = $("conversation").scrollHeight;
  return content;
}

function bufferMedia(msg, bitmap) {
  const binary = atob(msg.pcm);
  const buffer = audio.createBuffer(1, binary.length / 2, msg.rate);
  const values = buffer.getChannelData(0);
  for (let i = 0; i < values.length; i++) {
    let sample = binary.charCodeAt(i * 2) + 256 * binary.charCodeAt(i * 2 + 1);
    values[i] = (sample >= 32768 ? sample - 65536 : sample) / 32768;
  }
  buffered.push({buffer, bitmap, phase: msg.source_frame, turn: msg.turn, offset: msg.offset + buffer.length});
  bufferedSeconds += buffer.duration;
  scheduleBufferedAudio();
}

function queueMedia(msg) {
  decoding = decoding.then(async () => {
    if (active !== msg.turn) return;
    const jpeg = Uint8Array.from(atob(msg.jpeg), byte => byte.charCodeAt(0));
    const bitmap = await createImageBitmap(new Blob([jpeg], {type: "image/jpeg"}));
    if (active === msg.turn) bufferMedia(msg, bitmap);
    else bitmap.close();
  }).catch(() => {
    if (active !== msg.turn) return;
    ws.send(JSON.stringify({type: "stop", turn: active}));
    reset("本轮失败 · 人物画面无法解码");
  });
}

function scheduleBufferedAudio() {
  if (!buffered.length) return;

  clearTimeout(bufferTimer);
  let nextTime = schedule.reserve(audio.currentTime, bufferedSeconds, ended);
  if (nextTime === null) {
    if (schedule.retryAt !== null && bufferedSeconds + 1e-9 >= schedule.initial) {
      const delay = (schedule.retryAt - audio.currentTime) * 1000;
      bufferTimer = setTimeout(scheduleBufferedAudio, Math.max(4, delay));
    }
    $("status").textContent = "正在缓冲音画";
    return;
  }
  for (const {buffer, bitmap, phase, turn, offset} of buffered) {
    const source = audio.createBufferSource();
    source.buffer = buffer;
    source.connect(playback);
    const start = nextTime;
    nextTime += buffer.duration;
    playing.set(source, {start, end: nextTime, bitmap, phase, turn, offset});
    source.onended = () => {
      source.disconnect();
      if (turn !== active) return;
      // Rendering may finish before the last sample reaches the output device.
      updatePlayback();
    };
    source.start(start);
  }
  buffered.length = 0;
  bufferedSeconds = 0;
  $("status").textContent = "正在回答";
}

function audioOutputTime() {
  const {contextTime, performanceTime} = audio.getOutputTimestamp();
  if (!performanceTime) return audio.currentTime;
  return Math.min(audio.currentTime, contextTime + (performance.now() - performanceTime) / 1000);
}

function updatePlayback() {
  clearTimeout(outputTimer);
  if (!playing.size) return;
  drawPlayingMedia();
  const first = playing.values().next().value;
  if (first && first.end <= audio.currentTime) {
    outputTimer = setTimeout(updatePlayback, Math.max(4, (first.end - audioOutputTime()) * 1000));
  }
}

function drawPlayingMedia() {
  const now = audioOutputTime();
  let completed, speaking = false;
  for (const [source, frame] of playing) {
    if (frame.end <= now) {
      playing.delete(source);
      frame.bitmap.close();
      completed = frame;
      continue;
    }
    if (frame.start <= now) {
      speaking = true;
      if (displayedFrame !== frame) {
        frame.visibleUntilMs = performance.now() + (frame.end - now) * 1000;
        idle.follow(frame.phase);
        idle.frame(frame.phase);
        present(frame.bitmap, "speech");
        displayedFrame = frame;
      }
    }
    break;
  }
  if (!completed) return speaking;
  if (active === completed.turn && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({type: "media_progress", turn: completed.turn, offset: completed.offset}));
  }
  if (!playing.size && !ended) $("status").textContent = "正在缓冲音画";
  finish();
  return speaking;
}

function animate() {
  if (callClosed) return;
  const speaking = playing.size > 0 && drawPlayingMedia();
  if (!speaking && !schedule.holdSpeechPose(active, displayedFrame, performance.now())) {
    const leavingSpeech = mode === "speech";
    const frame = idle.next() || (leavingSpeech && idle.frame(0));
    if (frame && (displayedFrame !== frame || transitionAt !== undefined)) {
      present(frame, "idle");
      if (waitingForPortrait) {
        waitingForPortrait = false;
        $("mic-toggle").disabled = false;
      }
      displayedFrame = frame;
    } else if (leavingSpeech && !frame) {
      picture.clearRect(0, 0, canvas.width, canvas.height);
      displayedFrame = mode = transitionAt = undefined;
      $("poster-error").hidden = false;
    }
  }
  requestAnimationFrame(animate);
}

const microphone = setupMicrophone(ws, getAudio, message => {
  if (message.state === "transcript") void submitTranscript(message);
});
function ready(portrait) {
  waitingForPortrait = Boolean(portrait);
  $("open-library").hidden = !portrait;
  $("current-avatar").textContent = portrait?.name || "";
  $("hangup").disabled = false;
  $("mic-toggle").disabled = waitingForPortrait;
  document.querySelector(".stage").toggleAttribute("data-connected", true);
  reset(portrait?.error || "就绪");
  animate();
}

function closeCall(title) {
  if (callClosed) return;
  callClosed = true;
  microphone.stop();
  idle.close();
  reset(title);
  if (audio) void audio.close();
  $("mic-toggle").disabled = $("hangup").disabled = true;
  document.querySelector(".tools").hidden = true;
  document.querySelector(".stage-status").hidden = true;
  $("end-title").textContent = title;
  $("call-ended").hidden = false;
  if (!$("chat-panel").open) $("restart").focus();
}

export function selectPortrait(item) {
  closeCall("对话已结束");
  ws.close(1000);
  $("current-avatar").textContent = item.name;
  $("restart").focus();
}

$("hangup").onclick = () => {
  closeCall("对话已结束");
  ws.close(1000);
};
ws.onclose = () => closeCall("连接已断开");
$("restart").onclick = () => location.reload();
$("show-chat").onclick = () => {
  $("chat-panel").showModal();
  $("conversation").scrollTop = $("conversation").scrollHeight;
};
$("close-chat").onclick = () => $("chat-panel").close();
ws.onmessage = event => {
  if (callClosed) return;
  const msg = JSON.parse(event.data);
  if (msg.type === "portrait") { ready(msg.portrait); return; }
  if (msg.type === "voice" && msg.state === "speaking" && active && msg.stopped_turn === active) {
    reset("已被插话打断");
  }
  if (microphone.handleMessage(msg)) return;
  if (!active || msg.turn !== active) return;
  if (msg.type === "text") response.appendData(msg.text);
  if (msg.type === "media") queueMedia(msg);
  if (msg.type === "end") {
    void decoding.then(() => {
      if (msg.turn !== active) return;
      ended = true;
      scheduleBufferedAudio();
      finish();
    });
  }
  if (msg.type === "error") reset("本轮失败 · " + msg.text);
};

async function submitTranscript({text, capture, revision}) {
  if (callClosed || !text || ws.readyState !== WebSocket.OPEN) return;
  if (active) {
    ws.send(JSON.stringify({type: "stop", turn: active}));
    reset("已被插话打断");
  }
  const turn = ++sequence;
  active = turn;
  $("status").textContent = "正在准备回答";
  addLine("你 · 语音", text);
  response = addLine("AvatarRT", "");
  try {
    const {context} = getAudio();
    if (context.state !== "running") await context.resume();
    if (turn === active && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({
        type: "ask",
        turn,
        start_frame: idle.phase(schedule.initial),
        voice: {capture, revision},
      }));
    }
  } catch (error) {
    if (turn === active) reset("音频启动失败 · " + error.message);
  }
}
