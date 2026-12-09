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
  for (const [time, buffered] of [[2, 0.04], [2.04, 0.08], [2.08, 0.12]]) {
    assert.equal(s.reserve(time, buffered, false), null);
  }
  assert.equal(s.reserve(2.12, 0.16, false), 2.14);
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
