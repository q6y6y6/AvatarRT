import assert from "node:assert/strict";
import test from "node:test";
import { checkAvailability, disconnectReason, previewPortrait } from "../avatarrt/web/gateway.js";

test("readiness separates capacity from service failures and tolerates missing probes", async t => {
  let response;
  t.mock.method(globalThis, "fetch", async path => {
    assert.equal(path, "ready");
    return response;
  });
  response = Response.json({ready: true, sessions: 0, max_sessions: 1});
  assert.equal(await checkAvailability(), undefined);
  response = Response.json({ready: true, sessions: 1, max_sessions: 1});
  const capacity = disconnectReason({code: 1013, reason: "Session limit reached"});
  assert.deepEqual(await checkAvailability(), capacity);
  assert.match(capacity.title, /名额已满/);
  assert.equal(capacity.full, true);
  response = Response.json({ready: false, services: {speech: false}}, {status: 503});
  assert.deepEqual(await checkAvailability(), {title: "未确认语音合成服务就绪"});
  response = new Response(null, {status: 404});
  assert.equal(await checkAvailability(), undefined);
  response = new Response("offline", {status: 502});
  assert.match((await checkAvailability()).title, /未确认/);
});

test("busy portraits and slow clients are not described as a session limit", () => {
  const close = reason => disconnectReason({code: 1013, reason});
  assert.match(close("Portrait busy").title, /人物服务繁忙/);
  assert.match(close("Slow client").title, /过慢/);
  assert.equal(close("unknown").title, "服务繁忙");
});

test("the selected preview can differ from the avatar still serving a call", async t => {
  const item = {id: "next", name: "下次通话", preview: "/api/avatars/next/preview"};
  let active = "previous";
  t.mock.method(globalThis, "fetch", async () => Response.json({active, next: "next", items: [item]}));
  assert.deepEqual(await previewPortrait(), {item, path: "api/avatars/next/preview"});
  active = item.id;
  assert.deepEqual(await previewPortrait(), {item, path: "avatar/idle.jpg"});
});
