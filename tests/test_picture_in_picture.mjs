import assert from "node:assert/strict";
import test from "node:test";
import { setupPictureInPicture } from "../avatarrt/web/picture-in-picture.js";

function controls(api) {
  const button = {hidden: true};
  const errors = [];
  globalThis.window = {documentPictureInPicture: api};
  globalThis.document = {getElementById: () => button, pictureInPictureEnabled: true};
  const view = setupPictureInPicture({width: 640, height: 360}, {
    setStatus: text => errors.push(text),
    moveAnimation: () => assert.fail("unexpected animation transfer"),
    mute: () => assert.fail("unexpected microphone action"),
  });
  return {button, errors, view};
}

test("only a supported and permitted document can offer picture-in-picture", async () => {
  const unsupported = controls();
  unsupported.view.enable();
  assert.equal(unsupported.button.hidden, true);

  const {button, view, errors} = controls({requestWindow: async () => { throw new Error("blocked"); }});
  document.pictureInPictureEnabled = false;
  view.enable();
  assert.equal(button.hidden, true);
  document.pictureInPictureEnabled = true;
  view.enable();
  assert.equal(button.hidden, false);
  await button.onclick();
  assert.equal(button.disabled, false);
  assert.match(errors[0], /无法打开画中画/);
});

test("a late window cannot become the picture-in-picture of a later call", async () => {
  let resolve, closed = false;
  const {button, view, errors} = controls({requestWindow: () => new Promise(done => { resolve = done; })});
  view.enable();
  const pending = button.onclick();
  assert.equal(button.disabled, true);
  view.close();
  assert.equal(button.hidden, true);
  view.enable();
  resolve({close() { closed = true; }});
  await pending;
  assert.equal(closed, true);
  assert.equal(button.hidden, false);
  assert.equal(button.disabled, false);
  assert.deepEqual(errors, []);
});
