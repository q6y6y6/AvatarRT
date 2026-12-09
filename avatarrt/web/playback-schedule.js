// Reserve a contiguous stretch of the audio clock for already decoded audio/video pairs.
export class PlaybackSchedule {
  constructor(bufferMs) {
    this.initial = [80, 160, 320].includes(bufferMs) ? bufferMs / 1000 : 0.32;
    this.reset();
  }

  reset() {
    this.target = this.initial;
    this.end = 0;
  }

  holdSpeechPose(turn, frame, nowMs) {
    // A short underrun in low-latency mode should not start two idle/speech dissolves.
    return this.initial === 0.08 && turn > 0 && frame?.turn === turn &&
      nowMs < frame.visibleUntilMs + 220;
  }

  reserve(now, duration, ended) {
    let start = this.end;
    if (start <= now) {
      if (this.end > 0) {
        this.target = Math.min(0.32, this.target * 2);
        this.end = 0;
      }
      if (!ended && duration + 1e-9 < this.target) return null;
      start = now + 0.02;
    }
    this.end = start + duration;
    return start;
  }
}
