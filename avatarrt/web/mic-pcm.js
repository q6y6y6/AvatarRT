import { EchoFilter } from "./echo-filter.js";

const OUTPUT_RATE = 16000;
const FRAME_SAMPLES = 512;

class MicrophonePCM extends AudioWorkletProcessor {
  constructor() {
    super();
    this.width = sampleRate / OUTPUT_RATE;
    this.remaining = this.width;
    this.total = 0;
    this.echo = new EchoFilter(sampleRate);
    this.allocateFrame();
  }

  allocateFrame() {
    this.frame = new DataView(new ArrayBuffer(FRAME_SAMPLES * 2));
    this.length = 0;
  }

  process(inputs) {
    const input = inputs[0][0];
    if (!input) return true;
    const playback = inputs[1][0];
    // Carry fractional sample coverage across renders, including at 44.1 kHz.
    for (let i = 0; i < input.length; i++) {
      const value = this.echo.sample(input[i], playback?.[i] ?? 0);
      let weight = 1;
      while (weight > 0) {
        const used = Math.min(weight, this.remaining);
        this.total += used * value;
        weight -= used;
        this.remaining -= used;
        if (this.remaining > 1e-8) continue;
        const sample = Math.max(-1, Math.min(1, this.total / this.width));
        this.frame.setInt16(this.length * 2, Math.round(sample * 32767), true);
        this.length++;
        this.remaining = this.width;
        this.total = 0;
        if (this.length === FRAME_SAMPLES) {
          this.port.postMessage(this.frame.buffer, [this.frame.buffer]);
          this.allocateFrame();
        }
      }
    }
    return true;
  }
}

registerProcessor("mic-pcm", MicrophonePCM);
