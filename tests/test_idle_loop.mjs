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
