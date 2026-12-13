// Document PiP keeps the microphone indicator separate from the recorded avatar.
export function setupPictureInPicture(source, {moveAnimation, setStatus, mute}) {
  const button = document.getElementById("picture-in-picture");
  const api = window.documentPictureInPicture;
  let view, generation = 0;

  function draw() {
    if (!view) return;
    const {canvas, picture} = view;
    if (canvas.width !== source.width) canvas.width = source.width;
    if (canvas.height !== source.height) canvas.height = source.height;
    picture.drawImage(source, 0, 0);
  }

  function showInput(state) {
    if (!view || view.input === state) return;
    view.input = state;
    view.stop.disabled = state === "off";
    view.status.dataset.input = state;
    view.status.textContent = {on: "麦克风开启", paused: "收音暂停", off: "麦克风关闭"}[state];
  }

  function leave(popup) {
    if (view?.popup !== popup) return;
    view = null;
    moveAnimation(window);
    button.setAttribute("aria-pressed", "false");
    button.title = "画中画";
  }

  function exit() {
    if (!view) return;
    const {popup} = view;
    leave(popup);
    popup.close();
  }

  button.onclick = async () => {
    if (view) return exit();
    const request = generation;
    button.disabled = true;
    let popup;
    try {
      const height = Math.min(480, Math.round(400 * source.height / source.width)) + 52;
      popup = await api.requestWindow({width: 400, height});
      if (popup.closed) return;
      if (request !== generation) return popup.close();

      const doc = popup.document;
      doc.documentElement.lang = "zh-CN";
      doc.title = "AvatarRT · 通话";
      doc.head.append(document.querySelector('link[rel="stylesheet"]').cloneNode());
      doc.body.className = "floating-call";
      doc.body.append(document.getElementById("floating-view").content.cloneNode(true));
      const stop = doc.querySelector("button");
      stop.onclick = () => {
        if (view?.popup === popup) mute();
      };
      const canvas = doc.querySelector("canvas");
      view = {popup, canvas, picture: canvas.getContext("2d"), status: doc.querySelector("span"), stop};
      popup.addEventListener("pagehide", () => leave(popup), {once: true});
      button.setAttribute("aria-pressed", "true");
      button.title = "关闭画中画";
      draw();
      moveAnimation(popup);
    } catch {
      popup?.close();
      if (request === generation) setStatus("浏览器无法打开画中画", true);
    } finally {
      if (request === generation) button.disabled = false;
    }
  };

  function enable() {
    button.hidden = typeof api?.requestWindow !== "function"
      || document.featurePolicy?.allowsFeature?.("picture-in-picture") === false
      || !document.pictureInPictureEnabled;
  }

  function close() {
    generation++;
    button.hidden = true;
    button.disabled = false;
    exit();
  }

  return {enable, draw, showInput, close};
}
