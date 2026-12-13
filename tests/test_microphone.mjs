import assert from "node:assert/strict";
import { getEventListeners } from "node:events";
import test from "node:test";
import { setImmediate } from "node:timers/promises";
import { inputLevel, setupMicrophone } from "../avatarrt/web/microphone.js";

function controls(getUserMedia, acknowledgements = false, openCall) {
  const elements = {};
  globalThis.window = new EventTarget();
  globalThis.document = Object.assign(new EventTarget(), {
    getElementById(id) {
      return elements[id] ??= Object.assign(new EventTarget(), {
        value: "", setAttribute(name, value) { this[name] = value; },
      });
    },
  });
  globalThis.Option = class {
    constructor(label, value) { this.label = label; this.value = value; }
  };
  document.getElementById("hold-to-talk").checked = false;
  const device = document.getElementById("mic-device");
  device.replaceChildren = (...options) => {
    device.options = options;
    device.value = options[0].value;
  };
  device.add = option => device.options.push(option);
  globalThis.isSecureContext = true;
  const mediaDevices = Object.assign(new EventTarget(), {getUserMedia});
  Object.defineProperty(globalThis, "navigator", {value: {mediaDevices}, configurable: true});
  const port = {
    postMessage(message) { this.lastMessage = message; },
    close() { this.closed = true; },
  };
  globalThis.AudioWorkletNode = class {
    port = port;
    connect() {}
    disconnect() {}
  };
  const playback = {connect() {}, disconnect() {}};
  const monitor = {
    connect(node, output, input) { this.connection = {node, output, input}; },
    disconnect(node) {
      assert.equal(node, this.connection.node);
      this.connection = null;
    },
  };
  const context = Object.assign(new EventTarget(), {
    state: "running", resume() {}, audioWorklet: {addModule() {}},
    createMediaStreamSource() { return playback; },
  });
  globalThis.WebSocket = {OPEN: 1};
  const sent = [];
  const ws = {
    readyState: WebSocket.OPEN, bufferedAmount: 0,
    send(value) { sent.push(typeof value === "string" ? JSON.parse(value) : value); },
  };
  const closeCall = () => microphone.close();
  const voice = [];
  openCall ??= async () => ({socket: ws, confirm() {}});
  const microphone = setupMicrophone({checkCall() {}, openCall}, () => ({context, playback, monitor}),
    event => voice.push(event),
    acknowledgements ? closeCall : undefined);
  return {context, elements, microphone, monitor, port, ws, sent, voice, toggle: elements["mic-toggle"]};
}

function media() {
  const track = Object.assign(new EventTarget(), {stop() { this.stopped = true; }});
  return {track, getTracks: () => [track], getAudioTracks: () => [track]};
}

test("the meter reads the little-endian microphone samples sent to the server", () => {
  assert.equal(inputLevel(new ArrayBuffer(1024)), -60);
  assert.equal(inputLevel(Uint8Array.of(0, 128).buffer), 0);
  assert.ok(Math.abs(inputLevel(Uint8Array.of(0, 64, 0, 192).buffer) + 6.0206) < 0.001);
});

test("no automatic permission prompt, explicit retry, selected device and backpressure cleanup", async () => {
  const stream = media();
  let requests = 0;
  const {elements, microphone, port, sent, toggle, ws} = controls(async ({audio}) => {
    if (++requests === 1) throw new DOMException("denied", "NotAllowedError");
    assert.deepEqual(audio.deviceId, {exact: "usb"});
    return stream;
  });
  await microphone.enable(true);
  assert.equal(requests, 0);
  toggle.onclick();
  await setImmediate();
  assert.match(elements["mic-status"].textContent, /允许麦克风/);
  assert.equal(sent.length, 0);
  elements["mic-device"].value = "usb";
  toggle.onclick();
  await setImmediate();
  const data = Uint8Array.of(0, 128).buffer;
  port.onmessage({data});
  assert.deepEqual(sent, [{type: "voice_start", capture: 2}, data]);
  assert.equal(elements["mic-meter"].value, 0);
  ws.bufferedAmount = 32 * 1024;
  port.onmessage({data});
  assert.deepEqual(sent[2], {type: "voice_stop", capture: 2});
  assert.equal(stream.track.stopped, true);
  assert.equal(port.lastMessage, "stop");
  assert.equal(port.closed, true);
  assert.equal(elements["mic-meter"].value, -60);
  assert.equal(toggle["aria-pressed"], "false");
});

test("cancelling a pending permission request releases a late stream without announcing it", async () => {
  const stream = media();
  let grant;
  const {microphone, sent, toggle} = controls(() => new Promise(resolve => { grant = resolve; }));
  await microphone.enable(true);
  toggle.onclick();
  await setImmediate();
  toggle.onclick();
  grant(stream);
  await setImmediate();
  assert.equal(stream.track.stopped, true);
  assert.deepEqual(sent, []);
});

test("an insecure page and an explicitly disabled voice service report distinct causes", async () => {
  const {elements, microphone, toggle} = controls(() => assert.fail("unexpected microphone access"));
  globalThis.isSecureContext = false;
  await microphone.enable(true);
  assert.equal(toggle.disabled, true);
  assert.match(elements["mic-status"].textContent, /HTTPS/);
  await microphone.enable(false);
  assert.match(elements["mic-status"].textContent, /未启用语音/);
});

test("a page policy can block microphone access even with site permission granted", async () => {
  const {elements, microphone, toggle} = controls(() => assert.fail("unexpected microphone access"));
  navigator.permissions = {query: async () => Object.assign(new EventTarget(), {state: "granted"})};
  document.featurePolicy = {allowsFeature: name => name !== "microphone"};
  await microphone.enable(true, true);
  assert.equal(toggle.disabled, true);
  assert.match(elements["mic-status"].textContent, /策略/);
  assert.match(elements["mic-check"].textContent, /管理员/);

  document.featurePolicy = {allowsFeature: () => true};
  await microphone.enable(true, true);
  assert.equal(toggle.disabled, false);
});

test("a detector stop releases its own stream, preserves the error and allows a fresh capture", async () => {
  const first = media(), second = media();
  const streams = [first, second];
  const {elements, microphone, port, sent, toggle} = controls(async () => streams.shift());
  await microphone.enable(true);
  toggle.onclick();
  await setImmediate();
  const lateAudio = port.onmessage;
  const failure = {type: "voice", state: "error", capture: 1, revision: 2, text: "语音识别失败，请重试。"};
  microphone.handleMessage(failure);
  assert.equal(elements["mic-status"].textContent, failure.text);
  assert.equal(first.track.stopped, undefined);
  port.onmessage({data: Uint8Array.of(0, 128).buffer});
  assert.equal(elements["mic-meter"].value, 0);

  const stopped = {...failure, stopped: true, text: "语音检测失败，请重新开启麦克风"};
  microphone.handleMessage(stopped);
  assert.equal(first.track.stopped, true);
  assert.equal(port.onmessage, null);
  assert.equal(port.closed, true);
  assert.equal(elements["mic-meter"].value, -60);
  assert.equal(toggle["aria-pressed"], "false");
  assert.equal(toggle.disabled, false);
  microphone.handleMessage({type: "voice", capture: 1, state: "listening"});
  assert.equal(elements["mic-status"].textContent, stopped.text);
  assert.equal(sent.length, 2, "a server-side stop needs no voice_stop echo");

  toggle.onclick();
  await setImmediate();
  microphone.handleMessage({type: "voice", capture: 2, state: "listening"});
  microphone.handleMessage(stopped);
  lateAudio({data: new ArrayBuffer(1024)});
  assert.equal(second.track.stopped, undefined);
  assert.equal(sent.length, 3);
  assert.deepEqual(sent.at(-1), {type: "voice_start", capture: 2});
  assert.match(elements["mic-status"].textContent, /正在监听/);
});

test("switching devices releases late and active streams without stealing the new capture", async () => {
  const first = media(), second = media();
  const grants = [];
  const {elements, microphone, sent, toggle} = controls(() => new Promise(resolve => grants.push(resolve)));
  await microphone.enable(true);
  toggle.onclick();
  await setImmediate();
  elements["mic-device"].onchange();
  toggle.onclick();
  await setImmediate();
  grants[1](second);
  await setImmediate();
  grants[0](first);
  await setImmediate();
  assert.equal(first.track.stopped, true);
  assert.equal(second.track.stopped, undefined);
  elements["mic-device"].onchange();
  assert.equal(second.track.stopped, true);
  assert.deepEqual(sent, [{type: "voice_start", capture: 2}, {type: "voice_stop", capture: 2}]);
});

test("revoking microphone permission ends capture without waiting for a track event", async () => {
  const stream = media();
  const {microphone, sent, toggle} = controls(async () => stream);
  const permission = Object.assign(new EventTarget(), {state: "granted"});
  navigator.permissions = {query: async () => permission};
  await microphone.enable(true);
  toggle.onclick();
  await setImmediate();
  permission.state = "denied";
  permission.dispatchEvent(new Event("change"));
  assert.equal(stream.track.stopped, true);
  assert.deepEqual(sent.at(-1), {type: "voice_stop", capture: 1});
  permission.state = "granted";
  permission.dispatchEvent(new Event("change"));
  assert.equal(toggle["aria-pressed"], "false");
});

test("system mute overrides listening until input returns and late track events stay isolated", async () => {
  const first = media(), second = media();
  const streams = [first, second];
  const {elements, microphone, port, sent, toggle} = controls(async () => streams.shift());
  await microphone.enable(true);
  toggle.onclick();
  await setImmediate();
  const data = Uint8Array.of(0, 128).buffer;
  port.onmessage({data});
  first.track.muted = true;
  first.track.dispatchEvent(new Event("mute"));
  microphone.handleMessage({type: "voice", capture: 1, state: "listening"});
  port.onmessage({data});
  assert.equal(elements["mic-meter"].value, -60);
  assert.match(elements["mic-status"].textContent, /静音|暂停/);
  assert.equal(sent.length, 2);
  first.track.muted = false;
  first.track.dispatchEvent(new Event("unmute"));
  assert.match(elements["mic-status"].textContent, /正在监听/);
  port.onmessage({data});
  assert.equal(sent.length, 3);
  toggle.onclick();
  toggle.onclick();
  await setImmediate();
  microphone.handleMessage({type: "voice", capture: 2, state: "listening"});
  first.track.muted = true;
  first.track.dispatchEvent(new Event("mute"));
  assert.match(elements["mic-status"].textContent, /正在监听/);
});

test("capture and call listeners are released with their respective owners", async () => {
  const stream = media();
  const {microphone, toggle} = controls(async () => stream);
  const permission = Object.assign(new EventTarget(), {state: "granted"});
  navigator.permissions = {query: async () => permission};
  await microphone.enable(true);
  toggle.onclick();
  await setImmediate();
  assert.equal(getEventListeners(stream.track, "mute").length, 1);
  toggle.onclick();
  for (const event of ["mute", "unmute", "ended"]) {
    assert.equal(getEventListeners(stream.track, event).length, 0);
  }
  assert.equal(getEventListeners(permission, "change").length, 1);
  assert.equal(getEventListeners(navigator.mediaDevices, "devicechange").length, 1);
  microphone.close();
  assert.equal(getEventListeners(permission, "change").length, 0);
  assert.equal(getEventListeners(navigator.mediaDevices, "devicechange").length, 0);
});

test("a suspended audio context pauses the input meter until the browser resumes it", async () => {
  const {context, elements, microphone, port, toggle} = controls(async () => media());
  await microphone.enable(true);
  toggle.onclick();
  await setImmediate();
  microphone.handleMessage({type: "voice", capture: 1, state: "listening"});
  port.onmessage({data: Uint8Array.of(0, 128).buffer});
  assert.equal(elements["mic-meter"].value, 0);
  context.state = "suspended";
  context.dispatchEvent(new Event("statechange"));
  assert.equal(elements["mic-meter"].value, -60);
  assert.match(elements["mic-status"].textContent, /恢复音频/);
  context.state = "running";
  context.dispatchEvent(new Event("statechange"));
  assert.match(elements["mic-status"].textContent, /正在监听/);
  toggle.onclick();
  assert.equal(getEventListeners(context, "statechange").length, 0);
});

test("a burst after a main-thread stall can drain without dropping any microphone frames", async t => {
  let now = 0;
  t.mock.method(performance, "now", () => now);
  const stream = media();
  const {microphone, port, sent, toggle, ws} = controls(async () => stream);
  await microphone.enable(true);
  toggle.onclick();
  await setImmediate();
  for (let round = 0; round < 2; round++) {
    for (let frame = 0; frame < 28; frame++) {
      ws.bufferedAmount = frame * 1024;
      const data = new ArrayBuffer(1024);
      port.onmessage({data});
      assert.equal(sent.at(-1), data);
      now++;
    }
    now += 500;
  }
  assert.equal(stream.track.stopped, undefined);
  assert.equal(sent.length, 57);
});

test("a sustained microphone backlog releases the device and blocks retries until drained", async t => {
  let now = 0;
  t.mock.method(performance, "now", () => now);
  const first = media(), second = media();
  const streams = [first, second];
  const {elements, microphone, port, sent, toggle, ws} = controls(async () => streams.shift());
  await microphone.enable(true);
  toggle.onclick();
  await setImmediate();
  ws.bufferedAmount = 16 * 1024;
  const data = new ArrayBuffer(1024);
  for (now = 0; now < 128; now += 32) port.onmessage({data});
  assert.equal(first.track.stopped, undefined);
  port.onmessage({data});
  assert.equal(first.track.stopped, true);
  assert.match(elements["mic-status"].textContent, /发送积压/);
  assert.deepEqual(sent.at(-1), {type: "voice_stop", capture: 1});
  toggle.onclick();
  await setImmediate();
  assert.equal(streams.length, 1);
  ws.bufferedAmount = 0;
  toggle.onclick();
  await setImmediate();
  assert.deepEqual(sent.at(-1), {type: "voice_start", capture: 2});
});

test("a gateway without receipt support can stream past the acknowledgement limit", async () => {
  const stream = media();
  const {microphone, port, sent, toggle} = controls(async () => stream);
  await microphone.enable(true);
  toggle.onclick();
  await setImmediate();
  assert.deepEqual(sent[0], {type: "voice_start", capture: 1});
  const data = new ArrayBuffer(1024);
  for (let i = 0; i < 128; i++) port.onmessage({data});
  assert.equal(sent.length, 129);
  assert.equal(stream.track.stopped, undefined);
});

test("only valid receipts for the current capture advance the outstanding audio window", async () => {
  const stream = media();
  const {microphone, port, sent, toggle} = controls(async () => stream, true);
  await microphone.enable(true);
  toggle.onclick();
  await setImmediate();
  assert.deepEqual(sent[0], {type: "voice_start", capture: 1, ack: true});
  const ack = (frames, capture = 1) => microphone.handleMessage({type: "voice_ack", capture, frames});
  const data = new ArrayBuffer(1024);
  ack(0);
  for (let frame = 1; frame <= 160; frame++) {
    port.onmessage({data});
    if (frame % 16 === 0) ack(frame);
  }
  ack(16);
  stream.track.muted = true;
  for (let i = 0; i < 128; i++) port.onmessage({data});
  assert.equal(sent.length, 161);
  stream.track.muted = false;
  for (let i = 0; i < 95; i++) port.onmessage({data});
  ack(255, 2);
  for (const invalid of [256, "255", 254.5, -1, NaN, 0, 16]) ack(invalid);
  assert.equal(stream.track.stopped, undefined);
  port.onmessage({data});
  assert.equal(stream.track.stopped, true);
  assert.equal(sent.filter(value => value === data).length, 256);
  assert.deepEqual(sent.at(-1), {type: "voice_stop", capture: 1});
});

test("missing receipts are bounded from the first packet of each new capture", async () => {
  const streams = [media(), media()];
  const {microphone, port, sent, toggle} = controls(async () => streams.shift(), true);
  await microphone.enable(true);
  toggle.onclick();
  await setImmediate();
  const data = new ArrayBuffer(1024);
  for (let frame = 0; frame < 64; frame++) port.onmessage({data});
  microphone.handleMessage({type: "voice_ack", capture: 1, frames: 64});
  toggle.onclick();
  toggle.onclick();
  await setImmediate();
  for (let frame = 0; frame < 96; frame++) {
    if (frame === 64) microphone.handleMessage({type: "voice_ack", capture: 1, frames: 64});
    port.onmessage({data});
  }
  assert.deepEqual(sent.at(-1), {type: "voice_stop", capture: 2});
});

test("permission changes refresh the open settings and retire older device scans", async () => {
  const {elements, microphone, toggle} = controls(() => assert.fail("unexpected microphone access"));
  const device = elements["mic-device"];
  const permission = Object.assign(new EventTarget(), {state: "granted"});
  navigator.permissions = {query: async () => permission};
  function change(state) {
    permission.state = state;
    permission.dispatchEvent(new Event("change"));
  }
  const input = {kind: "audioinput", label: "USB microphone", deviceId: "usb"};
  navigator.mediaDevices.enumerateDevices = async () => [input];
  await microphone.enable(true);
  document.getElementById("settings").open = true;
  await microphone.refreshDevices();
  assert.equal(device.options.length, 2);
  device.value = "usb";

  let resolve;
  navigator.mediaDevices.enumerateDevices = () => new Promise(done => { resolve = done; });
  const pending = microphone.refreshDevices();
  change("denied");
  resolve([input]);
  await pending;
  assert.equal(device.options.length, 1);
  assert.equal(device.value, "");
  assert.equal(device.disabled, true);
  assert.equal(toggle.disabled, false);
  assert.match(elements["mic-check"].textContent, /允许麦克风/);
  navigator.mediaDevices.enumerateDevices = async () => [input];
  change("granted");
  await setImmediate();
  assert.equal(device.disabled, false);
  assert.equal(device.options.length, 2);
  assert.doesNotMatch(elements["mic-status"].textContent, /请在地址栏/);
  assert.equal(toggle["aria-pressed"], "false");

  device.value = "usb";
  microphone.close();
  assert.equal(device.disabled, true);
  assert.equal(device.value, "");
  assert.equal(device.options.length, 1);
});

async function holdControls(getUserMedia, openCall) {
  const ui = controls(getUserMedia, true, openCall);
  const {elements, microphone, toggle} = ui;
  await microphone.enable(true, true);
  const mode = elements["hold-to-talk"];
  mode.checked = true;
  mode.onchange();
  function press(repeat = false) {
    const event = Object.assign(new Event("keydown", {cancelable: true}), {key: " ", repeat});
    toggle.onkeydown(event);
    assert.ok(event.defaultPrevented);
  }
  const release = () => toggle.dispatchEvent(Object.assign(new Event("keyup"), {key: " "}));
  return {...ui, mode, press, release};
}

test("hold releases hardware before the final PCM and keeps recognition alive through a mode change", async () => {
  const stream = media();
  const {elements, microphone, mode, port, press, release, sent, toggle, voice} =
    await holdControls(async () => stream);
  press();
  await setImmediate();
  assert.deepEqual(sent[0], {type: "voice_start", capture: 1, ack: true, hold: true});
  microphone.handleMessage({type: "voice", capture: 1, state: "listening"});
  assert.equal(elements["mic-label"].textContent, "准备中");
  const frame = new ArrayBuffer(1024);
  port.onmessage({data: frame});
  assert.equal(elements["mic-label"].textContent, "松开发送");
  press(true);
  release();
  assert.equal(stream.track.stopped, true);
  assert.equal(port.lastMessage, "flush");
  assert.equal(toggle["aria-pressed"], "false");
  assert.equal(sent.length, 2);
  const tail = new ArrayBuffer(1024);
  const post = port.onmessage;
  post({data: tail});
  post({data: "flushed"});
  post({data: "flushed"});
  post({data: frame});
  press();
  mode.checked = false;
  mode.onchange();
  toggle.onclick();
  await setImmediate();
  assert.deepEqual(sent.slice(1), [frame, tail, {type: "voice_commit", capture: 1}]);
  const transcript = {type: "voice", state: "transcript", capture: 1, revision: 2, text: "你好"};
  microphone.handleMessage({...transcript, capture: 2});
  microphone.handleMessage(transcript);
  microphone.handleMessage(transcript);
  assert.deepEqual(voice, [transcript]);
  assert.equal(elements["mic-label"].textContent, "开启麦克风");
});

test("release before permission or service readiness cannot submit a held segment", async () => {
  const first = media(), second = media();
  let grant;
  const {microphone, port, press, release, sent} =
    await holdControls(() => new Promise(resolve => { grant = resolve; }));
  press();
  await setImmediate();
  release();
  grant(first);
  await setImmediate();
  assert.equal(first.track.stopped, true);
  assert.equal(sent.length, 0);
  press();
  await setImmediate();
  grant(second);
  await setImmediate();
  port.onmessage({data: new ArrayBuffer(1024)});
  release();
  microphone.handleMessage({type: "voice", state: "listening", capture: 2});
  assert.equal(second.track.stopped, true);
  assert.deepEqual(sent.at(-1), {type: "voice_stop", capture: 2});
  assert.equal(getEventListeners(window, "blur").length, 0);
});

test("losing focus, a server stop and a failed flush cancel only their own segment", async t => {
  t.mock.timers.enable({apis: ["setTimeout"]});
  const {microphone, port, press, release, sent} = await holdControls(async () => media());
  for (let capture = 1; capture <= 3; capture++) {
    press();
    await setImmediate();
    port.onmessage({data: new ArrayBuffer(1024)});
    microphone.handleMessage({type: "voice", state: "listening", capture});
    const post = port.onmessage;
    if (capture === 1) window.dispatchEvent(new Event("blur"));
    if (capture === 2) microphone.handleMessage({type: "voice", state: "error", capture, stopped: true, text: "已超时"});
    release();
    t.mock.timers.tick(1600);
    post({data: "flushed"});
    assert.equal(port.onmessage, null);
  }
  assert.deepEqual(sent.filter(m => m.type === "voice_stop").map(m => m.capture), [1, 3]);
  assert.equal(sent.some(m => m.type === "voice_commit"), false);
});

test("the click synthesized after a hold cannot turn on continuous capture", async () => {
  const {mode, sent, toggle} = await holdControls(async () => media());
  toggle.focus = toggle.setPointerCapture = () => {};
  const pointer = {type: "pointerdown", pointerId: 1, isPrimary: true, button: 0, preventDefault() {}};
  toggle.onpointerdown(pointer);
  await setImmediate();
  mode.checked = false;
  mode.onchange();
  toggle.onclick({detail: 1});
  await setImmediate();
  assert.deepEqual(sent.map(m => m.type), ["voice_start", "voice_stop"]);
  toggle.onpointerdown(pointer);
  toggle.onclick({detail: 1});
  await setImmediate();
  assert.deepEqual(sent.at(-1), {type: "voice_start", capture: 2, ack: true});
});

test("losing hold support on reconnect requires a fresh action before continuous capture", async () => {
  const {elements, microphone, sent, toggle} = controls(async () => media());
  elements["hold-to-talk"].checked = true;
  await microphone.enable(true);
  assert.equal(elements["hold-setting"].hidden, true);
  assert.equal(elements["mic-label"].textContent, "改用自由对话");
  toggle.onclick();
  const repeat = Object.assign(new Event("keydown", {cancelable: true}), {key: "Enter", repeat: true});
  toggle.onkeydown(repeat);
  assert.equal(repeat.defaultPrevented, true);
  await setImmediate();
  assert.equal(sent.length, 0);
  toggle.onclick();
  await setImmediate();
  assert.deepEqual(sent[0], {type: "voice_start", capture: 1});
});

test("the microphone takes its echo reference from the local volume stage", async () => {
  const {microphone, monitor, toggle} = controls(async () => media());
  await microphone.enable(true);
  toggle.onclick();
  await setImmediate();
  assert.equal(monitor.connection?.input, 1);
  assert.equal(monitor.connection.output, 0);
  toggle.onclick();
  assert.equal(monitor.connection, null);
});

test("free conversation only sends explicitly supported non-default endpoint pauses", async () => {
  const supported = [390, 550, 870];
  for (const [options, visible, selection, expected] of [
    [supported, true, "390", 390],
    [supported, true, "550", undefined],
    [supported, true, "870", 870],
    [undefined, false, "390", undefined],
    [["390", "550", "870"], false, "870", undefined],
    [[390, 550], false, "390", undefined],
  ]) {
    const {elements, microphone, sent, toggle} = controls(async () => media(), true);
    await microphone.enable(true, true, options);
    assert.equal(elements["pause-setting"].hidden, !visible);
    elements["voice-pause"].value = selection;
    toggle.onclick();
    await setImmediate();
    const start = {type: "voice_start", capture: 1, ack: true};
    if (expected !== undefined) start.pause_ms = expected;
    assert.deepEqual(sent[0], start);
    microphone.close();
    assert.equal(elements["pause-setting"].hidden, true);
  }
});

test("the endpoint pause is locked during permission and capture, and absent in hold mode", async () => {
  let grant;
  const {elements, microphone, sent, toggle} = controls(() => new Promise(resolve => { grant = resolve; }));
  await microphone.enable(true, true, [390, 550, 870]);
  const pause = elements["voice-pause"];
  pause.value = "390";
  toggle.onclick();
  await setImmediate();
  assert.equal(pause.disabled, true);
  pause.value = "870";
  grant(media());
  await setImmediate();
  assert.deepEqual(sent[0], {type: "voice_start", capture: 1, pause_ms: 390});
  assert.equal(pause.disabled, true);
  toggle.onclick();
  assert.equal(pause.disabled, false);
  const mode = elements["hold-to-talk"];
  mode.checked = true;
  mode.onchange();
  assert.equal(elements["pause-setting"].hidden, true);
  toggle.onkeydown({key: " ", preventDefault() {}});
  await setImmediate();
  grant(media());
  await setImmediate();
  assert.deepEqual(sent.at(-1), {type: "voice_start", capture: 2, hold: true});
  mode.checked = false;
  mode.onchange();
  assert.equal(elements["pause-setting"].hidden, false);
  assert.equal(pause.disabled, false);
  assert.equal(pause.value, "870");
});

test("the socket is opened after permission, retained on mute and never used by late captures", async () => {
  const streams = [media(), media(), media()];
  const pending = [];
  let attempt = 0, confirmed = 0;
  const {microphone, toggle, sent, ws} = controls(async () => {
    if (++attempt === 1) throw new DOMException("denied", "NotAllowedError");
    return streams.shift();
  }, false, signal => new Promise(resolve => pending.push({signal, resolve})));
  const call = {socket: ws, confirm() { confirmed++; }};
  await microphone.enable(true);
  toggle.onclick();
  await setImmediate();
  assert.equal(pending.length, 0);

  const first = streams[0];
  toggle.onclick();
  await setImmediate();
  assert.equal(pending.length, 1);
  assert.equal(sent.length, 0);
  toggle.onclick();
  assert.equal(first.track.stopped, true);
  assert.equal(pending[0].signal.aborted, true);
  toggle.onclick();
  await setImmediate();
  pending[0].resolve(call);
  await setImmediate();
  assert.equal(sent.length, 0);
  pending[1].resolve(call);
  await setImmediate();
  assert.equal(confirmed, 1);
  toggle.onclick();
  toggle.onclick();
  await setImmediate();
  assert.equal(pending.length, 2);
  assert.equal(confirmed, 1);
  assert.deepEqual(sent.map(message => message.type), ["voice_start", "voice_stop", "voice_start"]);
  microphone.close();
});

test("a first hold only keeps the call once both the service and the microphone are ready", async () => {
  let confirmed = 0, cancelled = 0;
  const {microphone, press, release, port, ws} = await holdControls(async () => media(), signal => {
    const cancel = () => { cancelled++; };
    signal.addEventListener("abort", cancel);
    return {socket: ws, confirm() { signal.removeEventListener("abort", cancel); confirmed++; }};
  });
  press();
  await setImmediate();
  microphone.handleMessage({type: "voice", state: "listening", capture: 1});
  release();
  assert.equal(cancelled, 1);
  assert.equal(confirmed, 0);
  press();
  await setImmediate();
  port.onmessage({data: new ArrayBuffer(1024)});
  assert.equal(confirmed, 0);
  microphone.handleMessage({type: "voice", state: "listening", capture: 2});
  assert.equal(confirmed, 1);
  release();
  assert.equal(cancelled, 1);
  microphone.close();
});

test("picture-in-picture can stop a free or held capture but never open one", async () => {
  const {context, microphone, mode, press, release, port, sent, toggle} = await holdControls(async () => media());
  assert.equal(microphone.inputState(), "off");
  microphone.mute();
  mode.checked = false;
  mode.onchange();
  toggle.onclick();
  await setImmediate();
  assert.equal(microphone.inputState(), "on");
  context.state = "suspended";
  assert.equal(microphone.inputState(), "paused");
  microphone.mute();
  microphone.mute();
  assert.equal(microphone.inputState(), "off");

  context.state = "running";
  mode.checked = true;
  mode.onchange();
  press();
  await setImmediate();
  microphone.handleMessage({type: "voice", state: "listening", capture: 2});
  port.onmessage({data: new ArrayBuffer(1024)});
  assert.equal(microphone.inputState(), "on");
  microphone.mute();
  release();
  assert.equal(microphone.inputState(), "off");
  assert.deepEqual(sent.map(m => m.type ?? "pcm"),
    ["voice_start", "voice_stop", "voice_start", "pcm", "voice_stop"]);
  assert.equal(port.lastMessage, "stop");
});
