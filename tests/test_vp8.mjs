import assert from "node:assert/strict";
import test from "node:test";
import { mediaSocketURL, readMessage, selectMediaMode } from "../avatarrt/web/media.js";
import { VP8Decoder } from "../avatarrt/web/vp8.js";

const config = {codec: "vp8", optimizeForLatency: true};
const gateway = {video_codec: "vp8", binary_media: true};
const key = {vp8: Uint8Array.of(0x50, 0x1c), offset: 0, rate: 22050};
const delta = {vp8: Uint8Array.of(0x31), offset: 882, rate: 22050};

test("VP8 requires an explicit offer and positive secure-browser support", async () => {
  let probes = 0;
  globalThis.EncodedVideoChunk = class {};
  globalThis.VideoDecoder = class {
    static async isConfigSupported(options) {
      probes++;
      assert.deepEqual(options, config);
      return {supported: true};
    }
  };
  globalThis.isSecureContext = false;
  assert.equal(await selectMediaMode(gateway), "binary");
  globalThis.isSecureContext = true;
  assert.equal(await selectMediaMode(null), "binary");
  assert.equal(await selectMediaMode({}, "vp8"), "binary");
  assert.equal(await selectMediaMode(gateway, "binary"), "binary");
  assert.equal(await selectMediaMode(gateway, "json"), "json");
  assert.equal(await selectMediaMode({...gateway, binary_media: false}), "json");
  assert.equal(probes, 0);
  assert.equal(await selectMediaMode(gateway), "vp8");
  assert.equal(probes, 1);
  VideoDecoder.isConfigSupported = async () => ({supported: false});
  assert.equal(await selectMediaMode(gateway), "binary");
  VideoDecoder.isConfigSupported = async () => { throw new Error("decoder unavailable"); };
  assert.equal(await selectMediaMode(gateway), "binary");
  delete globalThis.VideoDecoder;
  assert.equal(await selectMediaMode(gateway), "binary");
});

test("VP8 uses the same public mount, sample offset and zero-copy PCM layout as JPEG", () => {
  const page = "https://example.org/call/?buffer_ms=80";
  assert.equal(mediaSocketURL(page, "vp8"), "wss://example.org/call/ws?portrait=1&media=vp8");
  assert.equal(mediaSocketURL(page, "binary"), "wss://example.org/call/ws?portrait=1&media=binary");
  assert.equal(mediaSocketURL(page, "json"), "wss://example.org/call/ws?portrait=1");
  const data = Uint8Array.of(0, 0, 0, 1, 0, 0, 3, 114, 0, 0, 0, 50, 0, 0, 0, 2, 255, 127, 0x31).buffer;
  const frame = readMessage(data, "vp8");
  assert.deepEqual(frame, {...delta, type: "media", turn: 1, source_frame: 50, pcm: Uint8Array.of(255, 127)});
  assert.equal(frame.pcm.buffer, data);
  assert.equal(frame.vp8.buffer, data);
});

function decoderFixture() {
  let instance;
  const chunks = [];
  globalThis.EncodedVideoChunk = class {
    constructor(fields) { Object.assign(this, fields); }
  };
  globalThis.VideoDecoder = class {
    state = "unconfigured";
    constructor(callbacks) { Object.assign(this, callbacks); instance = this; }
    configure(options) { assert.deepEqual(options, config); this.state = "configured"; }
    decode(chunk) { chunks.push(chunk); }
    close() { assert.notEqual(this.state, "closed"); this.state = "closed"; }
  };
  const decoder = new VP8Decoder();
  return {decoder, instance, chunks};
}

test("video timestamps follow the audio clock and stale output is discarded", async () => {
  const {decoder, instance, chunks} = decoderFixture();
  const first = decoder.decode(key);
  assert.equal(chunks[0].type, "key");
  const image = {timestamp: 0};
  instance.output(image);
  assert.equal(await first, image);
  const next = decoder.decode(delta);
  assert.equal(chunks[1].type, "delta");
  assert.equal(chunks[1].timestamp, 40_000);
  let discarded = false;
  instance.output({timestamp: 0, close() { discarded = true; }});
  assert(discarded);
  instance.output({timestamp: 40_000});
  assert.equal((await next).timestamp, 40_000);
  decoder.close();
  assert.equal(instance.state, "closed");
});

test("key frames are required per turn, and errors or interrupts retire that decoder", async () => {
  const invalid = decoderFixture();
  await assert.rejects(invalid.decoder.decode(delta), /关键帧/);
  assert.equal(invalid.instance.state, "closed");
  const failed = decoderFixture();
  const decoding = failed.decoder.decode(key);
  failed.instance.error(new Error("corrupted data"));
  await assert.rejects(decoding, /corrupted/);
  assert.equal(failed.instance.state, "closed");
  const stopped = decoderFixture();
  const pending = stopped.decoder.decode(key);
  stopped.decoder.close();
  await assert.rejects(pending, /已结束/);
  let discarded = false;
  stopped.instance.output({timestamp: 0, close() { discarded = true; }});
  assert(discarded);
  stopped.decoder.close();
});

test("a stalled config probe or decoder cannot block the next connection", async t => {
  t.mock.timers.enable({apis: ["setTimeout"]});
  const {decoder, instance} = decoderFixture();
  globalThis.isSecureContext = true;
  VideoDecoder.isConfigSupported = () => new Promise(() => {});
  const mode = selectMediaMode(gateway);
  const pending = decoder.decode(key);
  t.mock.timers.tick(2000);
  assert.equal(await mode, "binary");
  await assert.rejects(pending, /超时/);
  assert.equal(instance.state, "closed");
});
