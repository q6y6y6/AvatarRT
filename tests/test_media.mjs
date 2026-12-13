import assert from "node:assert/strict";
import test from "node:test";
import { decodeAudio, mediaSocketURL, readMessage } from "../avatarrt/web/media.js";

const wire = Uint8Array.of(
  0, 0, 1, 2, 0, 0, 3, 4, 128, 0, 0, 1, 0, 0, 0, 8,
  0, 128, 255, 255, 0, 0, 255, 127,
  255, 216, 255, 217,
);

test("binary media and the JSON fallback decode to the same samples and frame", () => {
  const frame = readMessage(wire.buffer);
  assert.deepEqual(frame, readMessage(JSON.stringify({
    type: "media", turn: 258, offset: 772, source_frame: 2147483649, rate: 22050,
    pcm: "AID//wAA/38=", jpeg: "/9j/2Q==",
  })));
  assert.equal(frame.pcm.buffer, wire.buffer);
  assert.equal(frame.jpeg.buffer, wire.buffer);
  const context = {
    createBuffer(channels, length, rate) {
      assert.deepEqual([channels, length, rate], [1, 4, 22050]);
      const samples = new Float32Array(length);
      return {getChannelData: () => samples};
    },
  };
  const decoded = decodeAudio(context, frame);
  assert.deepEqual([...decoded.getChannelData(0)], [-1, -1 / 32768, 0, 32767 / 32768]);
});

test("control messages are still JSON and malformed binary frames are rejected", () => {
  const end = {type: "end", turn: 5};
  assert.deepEqual(readMessage(JSON.stringify(end)), end);
  assert.throws(() => readMessage(wire.slice(0, 15).buffer), RangeError);
  assert.throws(() => readMessage(JSON.stringify({type: "media", pcm: "AQ==", jpeg: "/9j/2Q=="})), RangeError);
  for (const length of [0, 7, 12, 14]) {
    const malformed = wire.slice();
    malformed[15] = length;
    assert.throws(() => readMessage(malformed.buffer), RangeError);
  }
});

test("the media socket keeps the public mount and transport without forwarding page options", () => {
  assert.equal(mediaSocketURL("http://127.0.0.1:19380/?buffer_ms=160", true),
    "ws://127.0.0.1:19380/ws?portrait=1&media=binary");
  assert.equal(mediaSocketURL("https://example.org/prefix/?media=json#call", false),
    "wss://example.org/prefix/ws?portrait=1");
  assert.equal(mediaSocketURL("https://example.org:8443/ui/avatar/", true),
    "wss://example.org:8443/ui/avatar/ws?portrait=1&media=binary");
});
