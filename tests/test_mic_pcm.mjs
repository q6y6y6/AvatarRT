import assert from "node:assert/strict";
import test from "node:test";

let Processor;
globalThis.AudioWorkletProcessor = class { port = {}; };
globalThis.registerProcessor = (_name, type) => { Processor = type; };
await import("../avatarrt/web/mic-pcm.js");

function recordTone(rate, frequency) {
  globalThis.sampleRate = rate;
  const processor = new Processor();
  const output = [];
  processor.port = {postMessage(bytes) { output.push(...new Int16Array(bytes)); }};
  for (let start = 0; start < rate; start += 128) {
    const samples = Float32Array.from({length: Math.min(128, rate - start)},
      (_, i) => 0.4 * Math.sin(2 * Math.PI * frequency * (start + i) / rate));
    processor.process([[samples], []]);
  }
  assert.equal(output.length, Math.floor(16000 / 512) * 512);
  const steady = output.slice(2048);
  return Math.sqrt(steady.reduce((sum, sample) => sum + (sample / 32768) ** 2, 0) / steady.length);
}

for (const rate of [44100, 48000, 96000]) {
  test(`microphone at ${rate} Hz preserves speech and suppresses out-of-band tones`, () => {
    assert.ok(Math.abs(recordTone(rate, 1000) - 0.4 / Math.sqrt(2)) < 0.005);
    assert.ok(recordTone(rate, 10000) < 0.001);
  });
}

test("delayed playback is suppressed at the capture rate", async () => {
  const { EchoFilter } = await import("../avatarrt/web/echo-filter.js");
  const echo = new EchoFilter(16000);
  const reference = new Float32Array(32000);
  let seed = 13, outputPower = 0, echoPower = 0;
  for (let i = 0; i < reference.length; i++) {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
    reference[i] = (seed / 2 ** 32 - 0.5) * 0.4;
    const input = 0.5 * (reference[i - 640] ?? 0);
    const output = echo.sample(input, reference[i]);
    if (i >= 16000) {
      outputPower += output * output;
      echoPower += input * input;
    }
  }
  assert.ok(outputPower < 0.01 * echoPower);
});

test("a stopped processor retires even when its audio context is still running", () => {
  globalThis.sampleRate = 48000;
  const processor = new Processor();
  assert.equal(processor.process([[], []]), true);
  processor.port.onmessage({data: "stop"});
  assert.equal(processor.process([[], []]), false);
});

test("the microphone retains a local tone during delayed avatar playback", () => {
  const rate = 48000;
  globalThis.sampleRate = rate;
  const processor = new Processor();
  const output = [];
  processor.port = {postMessage(bytes) { output.push(...new Int16Array(bytes)); }};
  const tone = (frequency, i) => Math.sin(2 * Math.PI * frequency * i / rate);
  const avatar = i => 0.15 * tone(440, i);
  const delay = rate * 0.08;
  for (let start = 0; start < 2 * rate; start += 128) {
    const playback = new Float32Array(128);
    const mic = new Float32Array(128);
    for (let j = 0; j < 128; j++) {
      const i = start + j;
      playback[j] = avatar(i);
      if (i >= delay) mic[j] = 0.45 * avatar(i - delay);
      if (i >= rate) mic[j] += 0.08 * tone(920, i);
    }
    processor.process([[mic], [playback]]);
  }
  const lastHalfSecond = output.slice(-8000);
  function amplitude(frequency) {
    let sin = 0, cos = 0;
    for (const [i, sample] of lastHalfSecond.entries()) {
      const phase = 2 * Math.PI * frequency * i / 16000;
      sin += sample * Math.sin(phase);
      cos += sample * Math.cos(phase);
    }
    return 2 * Math.hypot(sin, cos) / lastHalfSecond.length / 32768;
  }
  assert.ok(Math.abs(amplitude(920) - 0.08) < 0.01, "the local signal must reach the speech detector");
  assert.ok(amplitude(440) < 0.01, "the delayed speaker signal must be suppressed");
});

test("a release drains the last syllable in complete PCM frames without new input", () => {
  for (const rate of [44100, 48000, 96000]) {
    globalThis.sampleRate = rate;
    const processor = new Processor();
    const sent = [];
    processor.port.postMessage = value => sent.push(value);
    const input = new Float32Array(rate / 4);
    for (let i = input.length - Math.floor(rate / 100); i < input.length; i++) {
      input[i] = 0.3 * Math.sin(2 * Math.PI * 1000 * i / rate);
    }
    for (let i = 0; i < input.length; i += 128) processor.process([[input.subarray(i, i + 128)], []]);
    assert.ok(sent.every(bytes => !new Int16Array(bytes).some(Boolean)));
    const before = sent.length;
    processor.port.onmessage({data: "flush"});
    assert.equal(sent.at(-1), "flushed");
    const tail = sent.slice(before, -1);
    assert.ok(tail.length >= 1 && tail.length <= 3);
    assert.ok(tail.every(bytes => bytes.byteLength === 1024));
    const samples = tail.flatMap(bytes => [...new Int16Array(bytes)]);
    assert.ok(samples.filter(sample => Math.abs(sample) > 5000).length > 80);
    assert.equal(processor.process([[input], []]), false);
    processor.port.onmessage({data: "flush"});
    assert.equal(sent.length, before + tail.length + 1);
  }
});
