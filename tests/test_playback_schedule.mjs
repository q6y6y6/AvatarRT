import assert from "node:assert/strict";
import test from "node:test";
import { PlaybackSchedule } from "../avatarrt/web/playback-schedule.js";

test("playback waits for decoded pairs and queues adjacent frames without another lead", () => {
  const s = new PlaybackSchedule(80);
  assert.equal(s.reserve(1, 0.04, false), null);
  const start = s.reserve(1.04, 0.08, false);
  assert.equal(start, 1.06);
  assert.equal(s.reserve(1.08, 0.04, false), start + 0.08);
});

test("one underrun grows the target once and interruption resets it", () => {
  const s = new PlaybackSchedule(80);
  s.reserve(1, 0.08, false);
  // The first reservation ends at 1.10; the recovery deadline is 1.26.
  for (const [time, buffered] of [[1.11, 0.04], [1.15, 0.08], [1.19, 0.12]]) {
    assert.equal(s.reserve(time, buffered, false), null);
  }
  assert.equal(s.reserve(1.23, 0.16, false), 1.25);
  s.reset();
  assert.equal(s.reserve(3, 0.08, false), 3.02);
});

test("short final audio plays and unsupported buffer settings use the existing default", () => {
  const s = new PlaybackSchedule(0);
  assert.equal(s.reserve(1, 0.16, false), null);
  assert.equal(s.reserve(1, 0.16, true), 1.02);
});

test("a brief gap holds the displayed pose only on its own live turn", () => {
  const s = new PlaybackSchedule(80);
  const frame = {turn: 2, visibleUntilMs: 1000};
  assert.equal(s.holdSpeechPose(2, frame, 1205), true);
  assert.equal(s.holdSpeechPose(2, frame, 1220), false);
  assert.equal(s.holdSpeechPose(0, frame, 1001), false);
  assert.equal(s.holdSpeechPose(3, frame, 1001), false);
  assert.equal(s.holdSpeechPose(2, undefined, 1001), false);
  assert.equal(new PlaybackSchedule(160).holdSpeechPose(2, frame, 1001), false);
  assert.equal(new PlaybackSchedule(320).holdSpeechPose(2, frame, 1001), false);
});

test("recovery counts time since audio ran out and still needs the initial buffer", () => {
  const s = new PlaybackSchedule(160);
  s.reserve(1, 0.16, false);
  assert.equal(s.reserve(1.2, 0.16, false), null);
  const deadline = s.retryAt;
  assert.ok(Math.abs(deadline - 1.50) < 1e-9);
  assert.equal(s.reserve(deadline - 0.01, 0.20, false), null);
  assert.equal(s.retryAt, deadline);
  assert.equal(s.reserve(deadline, 0.20, false), deadline + 0.02);
  assert.equal(s.retryAt, null);
  assert.equal(s.reserve(3, 0.12, false), null);
  assert.equal(s.reserve(3.2, 0.16, false), 3.22);
});

test("reset forgets a pending recovery and end flushes a short tail", () => {
  const s = new PlaybackSchedule(160);
  s.reserve(1, 0.16, false);
  assert.equal(s.reserve(1.2, 0.04, false), null);
  s.reset();
  assert.equal(s.retryAt, null);
  assert.equal(s.reserve(2, 0.04, false), null);
  assert.equal(s.reserve(2, 0.04, true), 2.02);
});

test("480 ms buffering spans a complete LiveTalking batch and survives a retry", () => {
  const s = new PlaybackSchedule(480);
  assert.equal(s.reserve(1, 0.40, false), null);
  assert.equal(s.reserve(1.4, 0.48, false), 1.42);
  assert.equal(s.reserve(2, 0.40, false), null);
  assert.equal(s.target, 0.48);
  assert.equal(s.reserve(2.1, 0.40, true), 2.12);
});
