const MAX_JPEG_BYTES = 4 * 1024 * 1024;

// The phase counts forward through both halves of the source clip's ping-pong loop.
export class IdleLoop {
  constructor(onUnavailable) {
    this.onUnavailable = onUnavailable;
    this.blobs = new Map();
    this.bytes = 0;
    this.frames = new Map();
    this.pixels = 0;
    this.pending = new Set();
    this.controller = new AbortController();
    this.count = 1;
    this.fps = 25;
    this.follow(0);
    this.retryAt = 0;
  }

  follow(phase) {
    this.anchor = phase;
    this.anchorTime = performance.now();
  }

  get period() {
    return Math.max(1, 2 * (this.count - 1));
  }

  phase(leadSeconds) {
    const interval = 1000 / this.fps;
    const elapsed = Math.min(performance.now() - this.anchorTime, interval);
    return (this.anchor + Math.floor((elapsed + leadSeconds * 1000) / interval)) % this.period;
  }

  index(phase) {
    const position = phase % this.period;
    return Math.min(position, this.period - position);
  }

  remember(index, blob) {
    if (blob.size > MAX_JPEG_BYTES) return;
    if (!this.blobs.delete(index)) this.bytes += blob.size;
    this.blobs.set(index, blob);
    while (this.bytes > MAX_JPEG_BYTES) {
      const [oldest, image] = this.blobs.entries().next().value;
      this.blobs.delete(oldest);
      this.bytes -= image.size;
    }
  }

  async load(index) {
    if (this.frames.has(index) || this.pending.has(index) || this.pending.size >= 4 ||
        performance.now() < this.retryAt || this.controller.signal.aborted) return;
    this.pending.add(index);
    try {
      let response, blob = this.blobs.get(index);
      if (!blob) {
        response = await fetch("avatar/idle.jpg?frame=" + index, {signal: this.controller.signal});
        if (!response.ok) throw new Error("待机画面加载失败");
        blob = await response.blob();
        if (this.controller.signal.aborted) return;
      }
      const bitmap = await createImageBitmap(blob);
      if (this.controller.signal.aborted) {
        bitmap.close();
        return;
      }
      if (!this.frames.size) this.follow(0);
      if (response) {
        this.count = Number(response.headers.get("X-Avatar-Frames"));
        this.fps = Number(response.headers.get("X-Avatar-Fps"));
      }
      this.remember(index, blob);
      this.frames.set(index, bitmap);
      this.pixels += bitmap.width * bitmap.height;
      // Bound decoded memory even when the operator selects a long source video.
      while (this.pixels > 12 * 1024 * 1024 && this.frames.size > 1) {
        const [oldest, frame] = this.frames.entries().next().value;
        this.frames.delete(oldest);
        this.pixels -= frame.width * frame.height;
        frame.close();
      }
      this.onUnavailable(false);
    } catch {
      if (!this.controller.signal.aborted) {
        this.retryAt = performance.now() + 1500;
        if (!this.frames.size) this.onUnavailable(true);
      }
    } finally {
      this.pending.delete(index);
    }
  }

  prefetch(phase) {
    void this.load(this.index(phase));
  }

  frame(phase) {
    const index = this.index(phase);
    const bitmap = this.frames.get(index);
    if (bitmap) {
      this.frames.delete(index);
      this.frames.set(index, bitmap);
    }
    for (let ahead = 0; ahead < 4; ahead++) this.prefetch(phase + ahead);
    return bitmap;
  }

  next() {
    const now = performance.now();
    const interval = 1000 / this.fps;
    if (now - this.anchorTime >= interval) {
      const phase = (this.anchor + 1) % this.period;
      const bitmap = this.frame(phase);
      if (bitmap) {
        this.anchor = phase;
        // Leave the playhead at the last visible pose while a new frame is loading.
        this.anchorTime = Math.max(this.anchorTime + interval, now - interval / 2);
        return bitmap;
      }
    }
    return this.frame(this.anchor);
  }

  close() {
    this.controller.abort();
    this.blobs.clear();
    this.bytes = 0;
    for (const frame of this.frames.values()) frame.close();
    this.frames.clear();
    this.pixels = 0;
  }
}
