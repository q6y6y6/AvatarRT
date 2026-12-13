// Only the pointer or key that opened this capture can submit it.
export function watchHold(button, press, signal, release, cancel) {
  const listen = (target, type, listener) => target.addEventListener(type, listener, {signal});
  if (press.type === "pointerdown") {
    const id = press.pointerId;
    button.focus({preventScroll: true});
    button.setPointerCapture(id);
    listen(button, "pointerup", event => {
      if (event.pointerId !== id) return;
      const target = document.elementFromPoint(event.clientX, event.clientY);
      if (button.contains(target)) release();
      else cancel();
    });
    const lost = event => { if (event.pointerId === id) cancel(); };
    listen(button, "pointercancel", lost);
    listen(button, "lostpointercapture", lost);
  } else {
    listen(button, "keyup", event => {
      if (event.key !== press.key) return;
      event.preventDefault();
      release();
    });
  }
  listen(button, "keydown", event => { if (event.key === "Escape") cancel(); });
  listen(button, "blur", cancel);
  listen(window, "blur", cancel);
  listen(document, "visibilitychange", () => { if (document.hidden) cancel(); });
}
