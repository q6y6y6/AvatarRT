import assert from "node:assert/strict";
import test from "node:test";

let Processor;
globalThis.AudioWorkletProcessor = class {};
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
