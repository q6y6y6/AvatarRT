const CONFIG = {codec: "vp8", optimizeForLatency: true};
const TIMEOUT_MS = 1500;

export async function supportsVP8() {
  if (!globalThis.isSecureContext || !globalThis.EncodedVideoChunk || !globalThis.VideoDecoder?.isConfigSupported) {
    return false;
  }
  let timer;
  try {
    const result = await Promise.race([
      VideoDecoder.isConfigSupported(CONFIG),
      new Promise(resolve => { timer = setTimeout(resolve, TIMEOUT_MS); }),
    ]);
    return result?.supported === true;
  } catch {
    return false;
  } finally {
    clearTimeout(timer);
  }
}

// The playback queue submits one frame at a time, in audio sample order.
export class VP8Decoder {
  constructor() {
    this.decoder = new VideoDecoder({
      output: frame => {
        if (!this.pending || frame.timestamp !== this.pending.timestamp) {
          frame.close();
          return;
        }
        clearTimeout(this.timer);
        this.pending.resolve(frame);
        this.pending = null;
      },
      error: error => this.close(error),
    });
  }

  decode({vp8, offset, rate}) {
    const timestamp = Math.round(offset * 1_000_000 / rate);
    const type = vp8[0] & 1 ? "delta" : "key";
    return new Promise((resolve, reject) => {
      if (this.pending) throw new Error("上一帧尚未解码");
      this.pending = {timestamp, resolve, reject};
      this.timer = setTimeout(() => this.close(new Error("视频解码超时")), TIMEOUT_MS);
      try {
        if (this.decoder.state === "unconfigured") {
          if (type !== "key") throw new Error("缺少视频关键帧");
          this.decoder.configure(CONFIG);
        }
        this.decoder.decode(new EncodedVideoChunk({type, timestamp, data: vp8}));
      } catch (error) {
        this.close(error);
      }
    });
  }

  close(error) {
    clearTimeout(this.timer);
    if (this.pending) {
      this.pending.reject(error ?? new Error("本轮播放已结束"));
      this.pending = null;
    }
    if (this.decoder.state !== "closed") this.decoder.close();
  }
}
