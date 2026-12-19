import { setupPictureInPicture } from "./picture-in-picture.js";
import { checkAvailability, disconnectReason, loadCapabilities, previewPortrait } from "./gateway.js";
import { PlaybackSchedule } from "./playback-schedule.js";
import { IdleLoop } from "./idle-loop.js";
import { setupMicrophone } from "./microphone.js";
import { decodeAudio, mediaSocketURL, readMessage, selectMediaMode } from "./media.js";
import { VP8Decoder } from "./vp8.js";
import { setupConversation } from "./conversation.js";
import { setupRecording } from "./recording.js";
import { setupExpressions } from "./expressions.js";

const $ = id => document.getElementById(id);
const options = new URLSearchParams(location.search);
let capabilities, ws, schedule, microphone, idle;
let mediaMode, decoder, lastSourceFrame, preferJPEG = false;
let previewId = 0, animation, capacityFull = false;
export let callId = 0;
const conversation = setupConversation();
const canvas = $("avatar-frame");
const picture = canvas.getContext("2d");
const recording = setupRecording(canvas, getAudio);
const floating = setupPictureInPicture(canvas, {moveAnimation, setStatus, mute: () => microphone?.mute()});
let animationWindow = window;
const transition = document.createElement("canvas");
let mode, transitionAt;
let callClosed = false;
let submittedAt, audioGaps;
let audio, playback, monitor, active = 0, sequence = 0;
let ended = false, phrase = "";
let decoding = Promise.resolve(), displayedFrame;
const playing = new Map();
const buffered = [];
let bufferedSeconds = 0;
let outputTimer, bufferTimer;

function setStatus(text, failed = false) {
  if ($("status").textContent === text) return;
  $("status").textContent = text;
  document.querySelector(".stage-status").toggleAttribute("data-error", failed);
}

// A short dissolve covers the mouth change and any pose drift during network buffering.
function present(frame, nextMode) {
  const width = frame.displayWidth ?? frame.width;
  const height = frame.displayHeight ?? frame.height;
  const now = performance.now();
  if (mode && mode !== nextMode) {
    transition.width = canvas.width;
    transition.height = canvas.height;
    transition.getContext("2d").drawImage(canvas, 0, 0);
    transitionAt = now;
  }
  if (!mode || width !== canvas.width || height !== canvas.height) {
    canvas.toggleAttribute("data-wide", width >= height);
  }
  if (!mode && nextMode !== "preview") {
    recording.enable();
    floating.enable();
  }
  mode = nextMode;
  if (canvas.width !== width) canvas.width = width;
  if (canvas.height !== height) canvas.height = height;
  picture.drawImage(frame, 0, 0);
  const opacity = transitionAt === undefined ? 0 : 1 - (now - transitionAt) / 100;
  if (opacity > 0) {
    picture.globalAlpha = opacity;
    picture.drawImage(transition, 0, 0, canvas.width, canvas.height);
    picture.globalAlpha = 1;
  } else {
    transitionAt = undefined;
  }
  floating.draw();
  $("poster-error").hidden = true;
}

const volume = $("playback-volume");
volume.oninput = () => {
  const value = volume.valueAsNumber;
  const text = value ? value + "%" : "静音 · 0%";
  $("volume-value").textContent = text;
  volume.setAttribute("aria-valuetext", text);
  if (!monitor) return;

  // A short ramp avoids clicks when the user moves the slider during speech.
  const {gain} = monitor;
  const now = audio.currentTime;
  const start = gain.value;
  gain.cancelScheduledValues(now);
  if (audio.state === "running") {
    gain.setValueAtTime(start, now);
    gain.linearRampToValueAtTime(value / 100, now + 0.01);
  } else {
    gain.setValueAtTime(value / 100, now);
  }
};

function closeAudio() {
  if (!audio) return;
  audio.onstatechange = null;
  void audio.close();
  audio = playback = monitor = undefined;
  $("resume-audio").hidden = true;
}

function getAudio(signal) {
  if (!audio) {
    audio = new AudioContext();
    playback = audio.createGain();
    // Recording taps playback before the gain applied to speakers and the echo reference.
    monitor = audio.createGain();
    monitor.gain.value = volume.valueAsNumber / 100;
    playback.connect(monitor);
    monitor.connect(audio.destination);
    audio.onstatechange = () => {
      $("resume-audio").hidden = callClosed || audio.state === "running";
      $("resume-audio").textContent = "恢复音频";
    };
    audio.onstatechange();
  }
  if (signal && !ws) {
    signal.addEventListener("abort", () => { if (!ws) closeAudio(); }, {once: true});
  }
  return {context: audio, playback, monitor};
}

function reset(status, reason = "") {
  conversation.end(reason);
  active = 0;
  phrase = "";
  $("interrupt").disabled = true;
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
  schedule?.reset();
  decoder?.close();
  decoder = undefined;
  decoding = Promise.resolve();
  displayedFrame = undefined;
  setStatus(status, reason === "本轮失败");
}

function interrupt(status = "已打断", reason = "已打断") {
  if (!active) return;
  if (ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({type: "stop", turn: active}));
  reset(status, reason);
}

function finish() {
  if (active && ended && !playing.size && !buffered.length && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({type: "played", turn: active}));
    reset("就绪");
  }
}

function videoFailed(title = "视频解码失败") {
  preferJPEG = true;
  closeCall(title, "重新连接将改用 JPEG 画面，请再次开启麦克风", true);
}

function queueMedia(msg) {
  const caption = phrase;
  decoding = decoding.then(async () => {
    if (active !== msg.turn) return;
    const buffer = decodeAudio(audio, msg);
    let bitmap;
    if (msg.vp8) {
      decoder ??= new VP8Decoder();
      bitmap = await decoder.decode(msg);
    } else {
      bitmap = await createImageBitmap(new Blob([msg.jpeg], {type: "image/jpeg"}));
    }
    if (active !== msg.turn) {
      bitmap.close();
      return;
    }
    lastSourceFrame = msg.source_frame;
    buffered.push({buffer, bitmap, caption, phase: msg.source_frame, turn: msg.turn, offset: msg.offset + buffer.length});
    bufferedSeconds += buffer.duration;
    scheduleBufferedAudio();
  }).catch(() => {
    if (active !== msg.turn) return;
    if (msg.vp8) videoFailed();
    else interrupt("本轮音画无法解码，请重试", "本轮失败");
  });
}

function scheduleBufferedAudio() {
  if (!buffered.length) return;

  clearTimeout(bufferTimer);
  const previousEnd = schedule.end;
  let nextTime = schedule.reserve(audio.currentTime, bufferedSeconds, ended);
  if (nextTime === null) {
    if (schedule.retryAt !== null && bufferedSeconds + 1e-9 >= schedule.initial) {
      const delay = (schedule.retryAt - audio.currentTime) * 1000;
      bufferTimer = setTimeout(scheduleBufferedAudio, Math.max(4, delay));
    }
    setStatus("正在缓冲音画");
    return;
  }
  if (previousEnd && nextTime > previousEnd) $("audio-gaps").textContent = ++audioGaps;
  for (const {buffer, bitmap, caption, phase, turn, offset} of buffered) {
    const source = audio.createBufferSource();
    source.buffer = buffer;
    source.connect(playback);
    const start = nextTime;
    nextTime += buffer.duration;
    playing.set(source, {start, end: nextTime, bitmap, caption, phase, turn, offset});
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
  setStatus("正在回答");
}

function audioOutputTime() {
  if (!audio.getOutputTimestamp) return audio.currentTime;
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
        if (!decoder) idle.frame(frame.phase);
        try {
          present(frame.bitmap, "speech");
        } catch (error) {
          if (!decoder) throw error;
          videoFailed("视频显示失败");
          return false;
        }
        conversation.caption(frame.caption);
        displayedFrame = frame;
      }
    }
    break;
  }
  if (!completed) return speaking;
  if (active === completed.turn && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({type: "media_progress", turn: completed.turn, offset: completed.offset}));
  }
  if (!playing.size && !ended) setStatus("正在缓冲音画");
  finish();
  return speaking;
}

// Only the visible call window schedules frames when the original tab is in the background.
function moveAnimation(target) {
  const previous = animationWindow;
  animationWindow = target;
  if (callClosed) return;
  previous.cancelAnimationFrame(animation);
  animate();
}

function animate() {
  const speaking = playing.size > 0 && drawPlayingMedia();
  if (callClosed) return;
  // During VP8 playback, retain the last pose across gaps instead of downloading idle JPEGs.
  const holdVideo = decoder && mode === "speech";
  if (!speaking && !holdVideo && !schedule.holdSpeechPose(active, displayedFrame, performance.now())) {
    const usePoster = mode === "speech" && mediaMode !== "vp8";
    const frame = idle.next() || (usePoster && idle.frame(0));
    if (frame && (displayedFrame !== frame || transitionAt !== undefined)) {
      present(frame, "idle");
      displayedFrame = frame;
    } else if (usePoster && !frame) {
      picture.clearRect(0, 0, canvas.width, canvas.height);
      displayedFrame = mode = transitionAt = undefined;
      $("poster-error").hidden = false;
    }
  }
  if (animationWindow !== window) floating.showInput(microphone.inputState());
  animation = animationWindow.requestAnimationFrame(animate);
}

function setClosed(closed) {
  callClosed = closed;
  $("call-ended").hidden = !closed;
  $("hangup").disabled = closed;
  document.querySelector(".tools").hidden = closed;
  document.querySelector(".stage-meta").hidden = closed;
}

function showName(name, id) {
  const label = $("current-avatar");
  label.textContent = label.title = name || "";
  label.dataset.id = id || "";
}

async function showPoster(request, selected) {
  const hasLibrary = capabilities === null || capabilities.library === true;
  const {item, path} = hasLibrary || selected ? await previewPortrait(selected) : {path: "avatar/idle.jpg"};
  if (request !== previewId || callClosed) return;
  if (item) {
    showName(item.name, item.id);
    if (capabilities === null) $("open-library").hidden = false;
  }
  let frame;
  try {
    const response = await fetch(path, {cache: "no-store", signal: AbortSignal.timeout(5000)});
    if (request !== previewId || callClosed) return;
    if (!response.ok) throw new Error("人物预览暂不可用");
    frame = await createImageBitmap(await response.blob());
    if (request === previewId && !callClosed) present(frame, "preview");
  } catch {
    if (request === previewId && !callClosed) $("poster-error").textContent = "人物预览暂不可用";
  } finally {
    frame?.close();
  }
}

// A delayed library request must not cancel a newer permission request or handshake.
function retireSelections() {
  callId++;
  $("avatars").inert = false;
}

async function preview(selected) {
  const request = ++previewId;
  retireSelections();
  setClosed(false);
  $("open-library").hidden = true;
  $("poster-error").hidden = false;
  $("poster-error").textContent = "正在加载人物预览";
  showName();
  $("first-frame").textContent = $("audio-gaps").textContent = "—";
  setStatus("正在检查服务");
  capacityFull = false;
  checkAvailability().then(issue => {
    if (callClosed || request !== previewId) return;
    capacityFull = issue?.full === true;
    setStatus(issue?.title || "待接通", Boolean(issue));
  });

  const available = await loadCapabilities();
  const transport = await selectMediaMode(available, preferJPEG ? "binary" : options.get("media"));
  if (callClosed || request !== previewId) return;
  capabilities = available;
  mediaMode = transport;
  $("media-mode").textContent = {vp8: "VP8", binary: "JPEG", json: "JPEG · JSON"}[mediaMode];
  configureSpeakers(capabilities?.speakers);
  readExpressions = setupExpressions(capabilities?.emotions);
  schedule = new PlaybackSchedule(Number(options.get("buffer_ms") ?? capabilities?.buffer_ms));
  $("buffer-value").textContent = schedule.initial * 1000 + " ms";
  $("open-library").hidden = capabilities?.library !== true;
  void showPoster(request, selected);
  const missingReceipts = () => closeCall("语音服务未响应", "请检查网络和服务后重新连接", true, 4008);
  microphone = setupMicrophone({checkCall, openCall}, getAudio, message => {
    if (message.state === "transcript") void submitTranscript(message);
  }, capabilities?.voice_ack === true ? missingReceipts : undefined);
  void microphone.enable(
    capabilities?.voice !== false, capabilities?.voice_hold === true, capabilities?.voice_pause_ms,
  );
  if (previewId > 1 && !document.querySelector("dialog[open]")) $("mic-toggle").focus();
}

// Only a confirmed capacity limit blocks permission. Some external models lack health checks.
async function checkCall(signal) {
  retireSelections();
  if (!capacityFull) return;
  const issue = await checkAvailability();
  if (signal.aborted) return;
  if (issue?.full) {
    closeCall(issue.title, issue.detail, true);
    return;
  }
  capacityFull = false;
  setStatus(issue?.title || "待接通", Boolean(issue));
}

// The first capture owns the socket until the microphone confirms it is usable.
function openCall(signal) {
  let socket;
  try {
    socket = new WebSocket(mediaSocketURL(location.href, mediaMode));
  } catch {
    closeCall("无法接通", "请检查浏览器与服务地址", true);
    return;
  }
  socket.binaryType = "arraybuffer";
  socket.onclose = disconnected;
  return new Promise(resolve => {
    const timer = setTimeout(() => closeCall("接通超时", "请检查人物服务后重试", true), 18000);
    function cancel() {
      clearTimeout(timer);
      socket.onmessage = socket.onclose = null;
      socket.close();
      resolve();
    }
    signal.addEventListener("abort", cancel, {once: true});
    socket.onmessage = event => {
      let message;
      try {
        message = JSON.parse(event.data);
        if (message.type !== "portrait") throw new Error();
      } catch {
        closeCall("人物服务响应无效", "请检查服务版本后重试", true);
        return;
      }
      clearTimeout(timer);
      socket.onmessage = handleMessage;
      resolve({
        socket,
        confirm() {
          signal.removeEventListener("abort", cancel);
          ws = socket;
          ready(message.portrait);
        },
      });
    };
  });
}

function ready(portrait) {
  previewId++;
  if ($("current-avatar").dataset.id !== (portrait?.active || "")) {
    picture.clearRect(0, 0, canvas.width, canvas.height);
    $("poster-error").hidden = false;
  }
  mode = undefined;
  $("poster-error").textContent = "正在加载人物画面";
  if (capabilities === null) $("open-library").hidden = !portrait;
  showName(portrait?.name, portrait?.active);
  document.querySelector(".stage").toggleAttribute("data-connected", true);
  setStatus(portrait?.error || "已接通", Boolean(portrait?.error));
  conversation.clear();
  idle = new IdleLoop(unavailable => {
    $("poster-error").hidden = !unavailable;
    if (unavailable) $("poster-error").textContent = "待机画面不可用，正在重试";
  });
  animate();
}

function closeCall(title, detail = "", retry = false, code = 1000) {
  if (callClosed) return;
  setClosed(true);
  retireSelections();
  document.querySelector(".stage").removeAttribute("data-connected");
  animationWindow.cancelAnimationFrame(animation);
  animation = undefined;
  floating.close();
  microphone?.close();
  microphone = null;
  if (ws) {
    ws.onmessage = ws.onclose = null;
    ws.close(code);
    ws = null;
  }
  recording.close();
  idle?.close();
  idle = undefined;
  reset(title, "未播完");
  closeAudio();
  conversation.caption("");
  picture.clearRect(0, 0, canvas.width, canvas.height);
  mode = transitionAt = undefined;
  $("mic-toggle").disabled = true;
  $("end-title").textContent = title;
  const history = $("export-chat").disabled ? "" : "对话记录仍可导出，下次接通后清空。";
  $("end-detail").textContent = (detail ? detail + "。" : "") + history || "返回预览后，开启麦克风即可接通。";
  $("restart").textContent = retry ? "重新连接" : "开始新对话";
  if (!document.querySelector("dialog[open]")) $("restart").focus();
}

export function selectPortrait(item) {
  if (!ws) {
    hangup();
    void preview(item);
    return;
  }
  closeCall("对话已结束", "下次通话将使用「" + item.name + "」");
}

function hangup() {
  closeCall("对话已结束");
}

$("hangup").onclick = hangup;
window.addEventListener("pagehide", hangup);
$("interrupt").onclick = () => interrupt();
$("resume-audio").onclick = async () => {
  const context = audio;
  try {
    await context.resume();
  } catch {
    if (context === audio) $("resume-audio").textContent = "恢复失败，重试";
  }
};
$("restart").onclick = () => preview();
const portraitLayout = matchMedia("(orientation: portrait)");
function placeMeter() {
  const target = portraitLayout.matches ? $("feedback") : document.querySelector("footer");
  target.prepend(document.querySelector(".input-status"));
}
portraitLayout.addEventListener("change", placeMeter);
placeMeter();

let selectedSpeaker, readExpressions;
function configureSpeakers(speakers) {
  const select = $("speaker");
  select.replaceChildren();
  selectedSpeaker = undefined;
  $("speaker-setting").hidden = true;
  if (!Array.isArray(speakers)) return;
  const names = new Set();
  for (const value of speakers) {
    const name = typeof value === "string" ? value.trim() : "";
    if (name) names.add(name);
  }
  if (names.size > 1) {
    for (const name of names) select.add(new Option(name, name));
    select.selectedIndex = 0;
    select.onchange = () => {
      selectedSpeaker = select.selectedIndex > 0 ? select.value : undefined;
    };
    $("speaker-setting").hidden = false;
  }
}

$("fit-video").onchange = event => canvas.classList.toggle("show-all", event.target.checked);
$("show-settings").onclick = () => {
  $("settings").showModal();
  void microphone?.refreshDevices();
};
$("close-settings").onclick = () => $("settings").close();
if (document.fullscreenEnabled) {
  $("fullscreen").hidden = false;
  $("fullscreen").onclick = async () => {
    try {
      if (document.fullscreenElement) await document.exitFullscreen();
      else await document.querySelector(".room").requestFullscreen();
    } catch {
      setStatus("浏览器无法切换全屏", true);
    }
  };
  document.onfullscreenchange = () => {
    const label = document.fullscreenElement ? "退出全屏" : "全屏";
    $("fullscreen").title = label;
    $("fullscreen").setAttribute("aria-label", label);
  };
}

function disconnected(event) {
  const {title, detail} = disconnectReason(event);
  closeCall(title, detail, true);
}

function handleMessage(event) {
  if (callClosed) return;
  const received = performance.now();
  let msg;
  try {
    msg = readMessage(event.data, mediaMode);
  } catch {
    if (mediaMode === "vp8" && event.data instanceof ArrayBuffer) videoFailed();
    else closeCall("收到无效的服务消息");
    return;
  }
  if (msg.type === "voice" && msg.state === "speaking" && active && msg.stopped_turn === active) {
    reset("已被插话打断", "已打断");
  }
  if (microphone.handleMessage(msg)) return;
  if (!active || msg.turn !== active) return;
  if (msg.type === "text") {
    phrase = msg.text;
    conversation.append(phrase);
  }
  if (msg.type === "media") {
    if (submittedAt !== undefined) {
      $("first-frame").textContent = Math.round(received - submittedAt) + " ms";
      submittedAt = undefined;
    }
    queueMedia(msg);
  }
  if (msg.type === "end") {
    void decoding.then(() => {
      if (msg.turn !== active) return;
      if (submittedAt !== undefined) {
        interrupt("未收到回答音频，请重新提问", "本轮失败");
        return;
      }
      if (decoder) idle.prefetch(lastSourceFrame);
      ended = true;
      scheduleBufferedAudio();
      finish();
    });
  }
  if (msg.type === "error") reset("本轮失败 · " + msg.text, "本轮失败");
}

async function submitTranscript({text, capture, revision}) {
  if (callClosed || !text || ws.readyState !== WebSocket.OPEN) return;
  interrupt("已被插话打断");
  const turn = ++sequence;
  const speaker = selectedSpeaker;
  const expressions = readExpressions?.();
  active = turn;
  setStatus("正在准备回答");
  $("interrupt").disabled = false;
  $("first-frame").textContent = "—";
  audioGaps = 0;
  $("audio-gaps").textContent = "0";
  conversation.begin(text);
  try {
    const {context} = getAudio();
    if (context.state !== "running") await context.resume();
    if (turn === active && ws.readyState === WebSocket.OPEN) {
      submittedAt = performance.now();
      ws.send(JSON.stringify({
        type: "ask",
        turn,
        start_frame: idle.phase(schedule.initial),
        speaker,
        expressions,
        voice: {capture, revision},
      }));
    }
  } catch (error) {
    if (turn === active) reset("音频启动失败 · " + error.message, "本轮失败");
  }
}

await preview();
