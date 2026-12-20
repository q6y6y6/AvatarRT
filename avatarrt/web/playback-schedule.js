// Reserve a contiguous stretch of the audio clock for already decoded audio/video pairs.
export class PlaybackSchedule {
  constructor(bufferMs) {
    this.initial = [80, 160, 320, 480].includes(bufferMs) ? bufferMs / 1000 : 0.32;
    this.reset();
  }

  reset() {
    this.target = this.initial;
    this.end = 0;
    this.retryAt = null;
  }

  holdSpeechPose(turn, frame, nowMs) {
    // A short underrun in low-latency mode should not start two idle/speech dissolves.
    return this.initial === 0.08 && turn > 0 && frame?.turn === turn &&
      nowMs < frame.visibleUntilMs + 220;
  }

  reserve(now, duration, ended) {
    let start = this.end;
    if (start <= now) {
      if (this.end > 0 && this.retryAt === null) {
        this.target = Math.min(Math.max(0.32, this.initial), this.target * 2);
        this.retryAt = this.end + this.target;
      }
      const deadlineReached = this.retryAt !== null && now >= this.retryAt && duration + 1e-9 >= this.initial;
      if (!ended && duration + 1e-9 < this.target && !deadlineReached) return null;
      start = now + 0.02;
    }
    this.retryAt = null;
    this.end = start + duration;
    return start;
  }
}
