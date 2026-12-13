const BLOCK = 512; // 32 ms at the 16 kHz capture output rate.
const RING_MASK = 65535;

export class EchoFilter {
  static latencySamples = BLOCK;

  constructor(rate) {
    this.rate = rate;
    this.near = new Float32Array(BLOCK);
    this.cleaned = new Float32Array(BLOCK);
    this.reference = new Float32Array(RING_MASK + 1);
    this.clock = 0;
    this.lastPlayback = -Infinity;
    this.delay = 0;
    this.gain = 0;
    this.block = 0;
  }

  sample(input, playback) {
    const index = this.clock % BLOCK;
    const output = this.cleaned[index];
    this.near[index] = input;
    this.reference[this.clock & RING_MASK] = playback;
    if (Math.abs(playback) > 0.0003) this.lastPlayback = this.clock;
    this.clock++;
    if (this.clock % BLOCK === 0) this.finish(this.clock - BLOCK);
    return output;
  }

  measure(start, delay, stride) {
    let cross = 0, referencePower = 0, inputPower = 0;
    for (let i = 0; i < BLOCK; i += stride) {
      const x = this.reference[(start + i - delay) & RING_MASK];
      const y = this.near[i];
      cross += x * y;
      referencePower += x * x;
      inputPower += y * y;
    }
    return {
      correlation: cross * cross / (referencePower * inputPower + 1e-12),
      gain: cross / (referencePower + 1e-12),
    };
  }

  calibrate(start) {
    const limit = Math.min(start, Math.floor(0.8 * this.rate), RING_MASK - BLOCK);
    let best = 0, offset = 0, inputPower = 0;
    // Average four samples for the coarse delay search, then refine at single-sample steps.
    for (let i = 0; i < BLOCK; i += 16) {
      const y = this.near[i] + this.near[i + 1] + this.near[i + 2] + this.near[i + 3];
      inputPower += y * y;
    }
    if (inputPower < 0.0001) return;
    for (let delay = 0; delay <= limit; delay += 4) {
      let cross = 0, referencePower = 0;
      for (let i = 0; i < BLOCK; i += 16) {
        const k = start + i - delay;
        const x = this.reference[k & RING_MASK] + this.reference[(k + 1) & RING_MASK]
          + this.reference[(k + 2) & RING_MASK] + this.reference[(k + 3) & RING_MASK];
        const y = this.near[i] + this.near[i + 1] + this.near[i + 2] + this.near[i + 3];
        cross += x * y;
        referencePower += x * x;
      }
      const correlation = cross * cross / (referencePower * inputPower + 1e-12);
      if (correlation > best) {
        best = correlation;
        offset = delay;
      }
    }
    if (best < 0.58) return;
    let fit = {correlation: 0};
    for (let delay = Math.max(0, offset - 4); delay <= Math.min(limit, offset + 4); delay++) {
      const candidate = this.measure(start, delay, 2);
      if (candidate.correlation > fit.correlation) fit = {...candidate, delay};
    }
    if (fit.correlation > 0.66 && Math.abs(fit.gain) < 3) {
      this.delay = fit.delay;
      this.gain = fit.gain;
    }
  }

  finish(start) {
    if (start - this.lastPlayback > this.rate * 0.8) {
      this.cleaned.set(this.near);
      return;
    }
    let fit = this.measure(start, this.delay, 4);
    if (fit.correlation < 0.64 && this.block % 3 === 0) {
      this.calibrate(start);
      fit = this.measure(start, this.delay, 4);
    } else if (fit.correlation > 0.75 && Math.abs(fit.gain) < 3) {
      this.gain = fit.gain;
    }
    this.block++;
    // Subtract the correlated playback component and leave unrelated near-end speech.
    const gain = this.gain * fit.gain > 0 && fit.correlation > 0.045
      ? Math.sign(fit.gain) * Math.min(Math.abs(fit.gain), Math.abs(this.gain) * 1.25)
      : 0;
    let inputPower = 0, residualPower = 0;
    for (let i = 0; i < BLOCK; i++) {
      this.cleaned[i] = this.near[i] - gain * this.reference[(start + i - this.delay) & RING_MASK];
      inputPower += this.near[i] ** 2;
      residualPower += this.cleaned[i] ** 2;
    }
    // Quiet residue can still look like speech to the VAD. Suppress it only
    // when the block closely matches the reference and little energy remains.
    if (fit.correlation > 0.8 && residualPower < 0.22 * inputPower
        && residualPower / BLOCK < 0.02 ** 2) {
      this.cleaned.fill(0);
    }
  }
}
