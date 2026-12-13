import assert from "node:assert/strict";
import test from "node:test";
import { recordOutput, setupRecording } from "../avatarrt/web/recording.js";

function fixture() {
  const track = kind => ({kind, stop() { this.stopped = true; }});
  const frame = track("video"), output = track("audio");
  const tracks = [frame];
  const stream = {
    addTrack(item) { tracks.push(item); },
    getTracks() { return tracks; },
  };
  const canvas = {captureStream: fps => {
    assert.equal(fps, 25);
    return stream;
  }};
  const destination = {stream: {getAudioTracks: () => [output]}};
  const context = {createMediaStreamDestination: () => destination};
  const playback = {
    connect(node) { assert.equal(node, destination); this.connected = true; },
    disconnect(node) { assert.equal(node, destination); this.connected = false; },
  };
  return {canvas, audio: {context, playback}, frame, output, stream};
}

test("a recording joins the avatar output and canvas, flushes the last data and releases both tracks", async () => {
  const {canvas, audio, frame, output, stream} = fixture();
  let result;
  globalThis.MediaRecorder = class {
    constructor(input) {
      assert.equal(input, stream);
      assert.deepEqual(input.getTracks(), [frame, output]);
    }
    start() {
      this.state = "recording";
      this.ondataavailable({data: new Blob(["first"], {type: "video/webm"})});
    }
    stop() {
      this.state = "inactive";
      this.ondataavailable({data: new Blob(["last"])});
      this.onstop();
    }
  };
  const stop = recordOutput(canvas, audio, () => {}, file => { result = file; });
  assert.equal(audio.playback.connected, true);
  stop();
  stop();
  assert.equal(result.type, "video/webm");
  assert.equal(await result.text(), "firstlast");
  assert.equal(frame.stopped, true);
  assert.equal(output.stopped, true);
  assert.equal(audio.playback.connected, false);
});

test("a recorder that cannot start leaves the call's playback graph intact", () => {
  const {canvas, audio, frame, output} = fixture();
  globalThis.MediaRecorder = class {
    start() { throw new Error("encoder unavailable"); }
  };
  assert.throws(() => recordOutput(canvas, audio), /encoder unavailable/);
  assert.equal(frame.stopped, true);
  assert.equal(output.stopped, true);
  assert.equal(audio.playback.connected, false);
});

test("reconnecting during recorder finalization preserves the download before another recording", async () => {
  const {canvas, audio} = fixture();
  audio.context.state = "running";
  globalThis.AudioContext = class { createMediaStreamDestination() {} };
  const elements = {record: {setAttribute() {}}, "download-recording": {hidden: true}};
  globalThis.document = {getElementById: id => elements[id] ??= {}};
  let finalize;
  globalThis.MediaRecorder = class {
    start() { this.state = "recording"; }
    stop() {
      this.state = "inactive";
      finalize = () => {
        this.ondataavailable({data: new Blob(["last frame"], {type: "video/webm"})});
        this.onstop();
      };
    }
  };
  const recording = setupRecording(canvas, () => audio);
  recording.enable();
  await elements.record.onclick();
  recording.close();
  recording.enable();
  assert.equal(elements.record.disabled, true);
  finalize();
  assert.equal(elements.record.disabled, false);
  const link = elements["download-recording"];
  try {
    assert.equal(link.hidden, false);
    assert.equal(await (await fetch(link.href)).text(), "last frame");
    const url = link.href;
    recording.close();
    recording.enable();
    assert.equal(link.href, url);
  } finally {
    URL.revokeObjectURL(link.href);
  }
});
