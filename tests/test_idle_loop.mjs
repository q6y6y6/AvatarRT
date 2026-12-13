import assert from "node:assert/strict";
import test from "node:test";
import { IdleLoop } from "../avatarrt/web/idle-loop.js";

test("pending idle frames hold the visible pose before resuming in order", () => {
  const idle = new IdleLoop(() => {});
  idle.count = 4;
  // Reserve all requests as in flight; only frame zero has finished decoding.
  idle.pending = new Set([0, 1, 2, 3]);
  const frames = Array.from({length: 4}, () => ({width: 1, height: 1, close() {}}));
  idle.frames.set(0, frames[0]);
  idle.anchorTime -= 500;
  assert.equal(idle.next(), frames[0]);
  assert.equal(idle.anchor, 0);
  frames.forEach((frame, index) => idle.frames.set(index, frame));
  for (const expected of [1, 2, 3, 2, 1, 0, 1]) {
    idle.anchorTime -= 100;
    assert.equal(idle.next(), frames[expected]);
  }
  // The last speaking frame was on the returning half of the clip.
  idle.follow(4);
  idle.anchorTime -= 100;
  assert.equal(idle.next(), frames[1]);
  idle.close();
});

function mockPosters(t, bytes) {
  const requests = [];
  t.mock.method(globalThis, "fetch", async path => {
    requests.push(path);
    const data = new Uint8Array(bytes);
    return new Response(data, {headers: {"X-Avatar-Frames": "100", "X-Avatar-Fps": "25"}});
  });
  const original = globalThis.createImageBitmap;
  globalThis.createImageBitmap = async () => ({width: 640, height: 360, close() {}});
  t.after(() => {
    if (original) globalThis.createImageBitmap = original;
    else delete globalThis.createImageBitmap;
  });
  return requests;
}

test("revisiting idle poses decodes cached JPEGs without re-fetching the clip", async t => {
  const requests = mockPosters(t, 30 * 1024);
  const idle = new IdleLoop(unavailable => assert.equal(unavailable, false));
  for (let i = 0; i < 100; i++) await idle.load(i);
  assert.equal(idle.frames.has(0), false);
  assert(idle.pixels <= 12 * 1024 * 1024);
  for (let i = 98; i >= 0; i--) await idle.load(i);
  assert.equal(requests.length, 100);
  assert(idle.frames.has(0));
  idle.close();
  assert.equal(idle.blobs.size, 0);
  assert.equal(idle.bytes, 0);
  await idle.load(0);
  assert.equal(requests.length, 100);
});

test("compressed poses have an independent byte budget per connection", async t => {
  const requests = mockPosters(t, 1024 * 1024);
  const idle = new IdleLoop(() => {});
  for (let i = 0; i < 7; i++) await idle.load(i);
  assert.equal(idle.bytes, 4 * 1024 * 1024);
  assert.equal(idle.blobs.size, 4);
  assert(!idle.blobs.has(0));
  assert(idle.blobs.has(6));
  idle.close();
  const next = new IdleLoop(() => {});
  await next.load(6);
  assert.equal(requests.length, 8);
  next.close();
});
