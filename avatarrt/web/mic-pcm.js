import { EchoFilter } from "./echo-filter.js";

const OUTPUT_RATE = 16000;
const FRAME_SAMPLES = 512;
const PHASES = 64;

// Windowed-sinc low-pass kernels for fractional input positions. The history
// is shared across audio callbacks; both channels use the same sampling clock.
function kernels(rate, taps) {
  const cutoff = 0.45 * Math.min(1, OUTPUT_RATE / rate);
  return Array.from({length: PHASES}, (_, phase) => {
    const weights = new Float32Array(taps);
    let sum = 0;
    for (let i = 0; i < taps; i++) {
      const t = i - (taps - 1) / 2 - phase / PHASES;
      const angle = 2 * Math.PI * i / (taps - 1);
      const window = 0.42 - 0.5 * Math.cos(angle) + 0.08 * Math.cos(2 * angle);
      weights[i] = window * (t === 0 ? 2 * cutoff : Math.sin(2 * Math.PI * cutoff * t) / (Math.PI * t));
      sum += weights[i];
    }
    return weights.map(w => w / sum);
  });
}

class MicrophonePCM extends AudioWorkletProcessor {
  constructor() {
    super();
    this.taps = 2 * Math.ceil(sampleRate / 1000) + 1;
    this.weights = kernels(sampleRate, this.taps);
    this.mic = new Float32Array(this.taps * 2);
    this.reference = new Float32Array(this.taps * 2);
    this.cursor = 0;
    this.phase = 0;
    this.echo = new EchoFilter(OUTPUT_RATE);
    this.allocateFrame();
    this.port.onmessage = ({data}) => {
      if (data === "flush" && !this.stopped) this.flush();
      if (data === "stop" || data === "flush") this.stopped = true;
    };
  }

  flush() {
    // The input track has stopped. Push silence through both filters and zero-pad the final packet.
    const tail = this.taps + Math.ceil(EchoFilter.latencySamples * sampleRate / OUTPUT_RATE);
    this.process([[new Float32Array(tail)], []]);
    if (this.length) this.port.postMessage(this.frame.buffer, [this.frame.buffer]);
    this.port.postMessage("flushed");
  }

  allocateFrame() {
    this.frame = new DataView(new ArrayBuffer(FRAME_SAMPLES * 2));
    this.length = 0;
  }

  process(inputs) {
    if (this.stopped) return false;
    const input = inputs[0][0];
    if (!input) return true;
    const playback = inputs[1][0];
    for (let i = 0; i < input.length; i++) {
      const cursor = this.cursor;
      this.mic[cursor] = this.mic[cursor + this.taps] = input[i];
      this.reference[cursor] = this.reference[cursor + this.taps] = playback?.[i] ?? 0;
      this.phase += OUTPUT_RATE;
      while (this.phase >= sampleRate) {
        this.phase -= sampleRate;
        const weights = this.weights[Math.floor(this.phase * PHASES / OUTPUT_RATE)];
        let near = 0, far = 0;
        for (let j = 0; j < this.taps; j++) {
          near += weights[j] * this.mic[cursor + j];
          far += weights[j] * this.reference[cursor + j];
        }
        const sample = Math.max(-1, Math.min(1, this.echo.sample(near, far)));
        this.frame.setInt16(this.length++ * 2, Math.round(sample * 32767), true);
        if (this.length === FRAME_SAMPLES) {
          this.port.postMessage(this.frame.buffer, [this.frame.buffer]);
          this.allocateFrame();
        }
      }
      this.cursor = cursor ? cursor - 1 : this.taps - 1;
    }
    return true;
  }
}

registerProcessor("mic-pcm", MicrophonePCM);
