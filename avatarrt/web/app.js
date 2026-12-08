import { setupMicrophone } from "./microphone.js";

const $ = id => document.getElementById(id);
const ws = new WebSocket(location.origin.replace(/^http/, "ws") + "/ws");
const prerollSeconds = 0.32;
const canvas = $("avatar-frame");
const picture = canvas.getContext("2d");
const poster = new Image();
const posterUrl = "/avatar/idle.jpg";
let audio, playback, active = 0, sequence = 0, manualTurn = 0;
let nextTime = 0, ended = false, response;
let decoding = Promise.resolve(), displayedFrame;
const playing = new Map();
const buffered = [];
let bufferedSeconds = 0;

function draw(frame) {
  if (canvas.width !== frame.width) canvas.width = frame.width;
  if (canvas.height !== frame.height) canvas.height = frame.height;
  picture.drawImage(frame, 0, 0);
}

poster.onload = () => { if (!displayedFrame) draw(poster); };
poster.src = posterUrl;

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
  for (const [source, frame] of playing) {
    source.stop();
    frame.bitmap.close();
  }
  playing.clear();
  for (const frame of buffered) frame.bitmap.close();
  buffered.length = 0;
  bufferedSeconds = 0;
  ended = false;
  nextTime = 0;
  decoding = Promise.resolve();
  displayedFrame = undefined;
  if (poster.naturalWidth) draw(poster);
  else picture.clearRect(0, 0, canvas.width, canvas.height);
  $("stop").disabled = true;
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
  line.scrollIntoView({block: "nearest"});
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
  buffered.push({buffer, bitmap, turn: msg.turn, offset: msg.offset + buffer.length});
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

  const now = audio.currentTime;
  if (nextTime <= now) {
    if (!ended && bufferedSeconds < prerollSeconds) {
      $("status").textContent = "正在缓冲音画";
      return;
    }
    // Give a new run a scheduling lead. Adjacent buffers share the same boundary.
    nextTime = now + 0.02;
  }
  for (const {buffer, bitmap, turn, offset} of buffered) {
    const source = audio.createBufferSource();
    source.buffer = buffer;
    source.connect(playback);
    const start = nextTime;
    nextTime += buffer.duration;
    playing.set(source, {start, end: nextTime, bitmap, turn, offset});
    source.onended = () => source.disconnect();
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

function drawPlayingMedia() {
  const now = audioOutputTime();
  let completed;
  for (const [source, frame] of playing) {
    if (frame.end <= now) {
      playing.delete(source);
      frame.bitmap.close();
      completed = frame;
      continue;
    }
    if (frame.start <= now) {
      if (displayedFrame !== frame) {
        draw(frame.bitmap);
        displayedFrame = frame;
      }
    }
    break;
  }
  if (!completed) return;
  if (active === completed.turn && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({type: "media_progress", turn: completed.turn, offset: completed.offset}));
  }
  if (!playing.size && !ended) $("status").textContent = "正在缓冲音画";
  finish();
}

function animate() {
  if (playing.size) drawPlayingMedia();
  requestAnimationFrame(animate);
}
animate();

const handleVoiceMessage = setupMicrophone(ws, getAudio, message => {
  if (message.state === "transcript" && message.manual_turn === manualTurn) {
    const {capture, revision, text} = message;
    void submitQuestion(text, {capture, revision});
  }
});
ws.onopen = () => { $("ask").disabled = false; reset("就绪"); };
ws.onclose = () => { $("ask").disabled = true; reset("连接已关闭，请刷新页面"); };
ws.onmessage = event => {
  const msg = JSON.parse(event.data);
  if (msg.type === "voice" && msg.state === "speaking" && active && msg.stopped_turn === active) {
    reset("已被插话打断");
  }
  if (handleVoiceMessage(msg)) return;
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

$("stop").onclick = () => {
  ws.send(JSON.stringify({type: "stop", turn: active}));
  reset("已打断");
};

async function submitQuestion(question, voice) {
  if (!question || ws.readyState !== WebSocket.OPEN) return;
  if (active) $("stop").click();
  if (poster.complete && !poster.naturalWidth) poster.src = posterUrl;
  const turn = ++sequence;
  if (!voice) {
    manualTurn = turn;
    $("question").value = "";
  }
  active = turn;
  $("stop").disabled = false;
  $("status").textContent = "正在准备回答";
  addLine(voice ? "你 · 语音" : "你", question);
  response = addLine("AvatarRT", "");
  try {
    const {context} = getAudio();
    if (context.state !== "running") await context.resume();
    if (turn === active && ws.readyState === WebSocket.OPEN) {
      const input = voice ? {voice} : {text: question};
      ws.send(JSON.stringify({type: "ask", turn, ...input}));
    }
  } catch (error) {
    if (turn === active) reset("音频启动失败 · " + error.message);
  }
}

document.querySelector("form").onsubmit = event => {
  event.preventDefault();
  void submitQuestion($("question").value.trim());
};
