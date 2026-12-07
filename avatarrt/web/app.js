const $ = id => document.getElementById(id);
const ws = new WebSocket(location.origin.replace(/^http/, "ws") + "/ws");
let audio, active = 0, sequence = 0, nextTime = 0, ended = false, response;
const playing = new Map();

function reset(status) {
  active = 0;
  for (const source of playing.keys()) source.stop();
  playing.clear();
  ended = false;
  nextTime = 0;
  $("mouth").style.transform = "";
  $("stop").disabled = true;
  $("status").textContent = status;
}

function finish() {
  if (active && ended && !playing.size) {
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

function schedule(msg) {
  const binary = atob(msg.pcm);
  const buffer = audio.createBuffer(1, binary.length / 2, msg.rate);
  const values = buffer.getChannelData(0);
  for (let i = 0; i < values.length; i++) {
    let sample = binary.charCodeAt(i * 2) + 256 * binary.charCodeAt(i * 2 + 1);
    values[i] = (sample >= 32768 ? sample - 65536 : sample) / 32768;
  }
  const source = audio.createBufferSource();
  source.buffer = buffer;
  source.connect(audio.destination);
  const start = Math.max(nextTime, audio.currentTime + 0.02);
  nextTime = start + buffer.duration;
  playing.set(source, {start, end: nextTime, mouth: msg.mouth});
  source.onended = () => {
    source.disconnect();
    playing.delete(source);
    finish();
  };
  source.start(start);
}

function animate() {
  let openness = 0;
  for (const frame of playing.values()) {
    if (frame.start <= audio.currentTime && audio.currentTime < frame.end) {
      openness = frame.mouth;
      break;
    }
  }
  $("mouth").style.transform = "scaleY(" + (1 + openness * 4) + ")";
  requestAnimationFrame(animate);
}
animate();

ws.onopen = () => { $("ask").disabled = false; reset("就绪"); };
ws.onclose = () => { $("ask").disabled = true; reset("连接已关闭，请刷新页面"); };
ws.onmessage = event => {
  const msg = JSON.parse(event.data);
  if (!active || msg.turn !== active) return;
  if (msg.type === "text") response.appendData(msg.text);
  if (msg.type === "media") {
    schedule(msg);
    $("status").textContent = "正在回答";
  }
  if (msg.type === "end") { ended = true; finish(); }
  if (msg.type === "error") reset("本轮失败 · " + msg.text);
};

$("stop").onclick = () => {
  ws.send(JSON.stringify({type: "stop", turn: active}));
  reset("已打断");
};

document.querySelector("form").onsubmit = async event => {
  event.preventDefault();
  const question = $("question").value.trim();
  if (!question || ws.readyState !== WebSocket.OPEN) return;
  if (active) $("stop").click();
  const turn = ++sequence;
  active = turn;
  $("stop").disabled = false;
  $("status").textContent = "正在准备回答";
  $("question").value = "";
  addLine("你", question);
  response = addLine("AvatarRT", "");
  try {
    audio ??= new AudioContext();
    await audio.resume();
    if (turn === active) ws.send(JSON.stringify({type: "ask", turn, text: question}));
  } catch (error) {
    if (turn === active) reset("音频启动失败 · " + error.message);
  }
};
