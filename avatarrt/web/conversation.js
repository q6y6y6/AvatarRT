export function setupConversation() {
  const panel = document.getElementById("chat-panel");
  const log = document.getElementById("conversation");
  const download = document.getElementById("export-chat");
  const captions = document.getElementById("captions");
  const toggle = document.getElementById("captions-toggle");
  let response, hideTimer;
  let enabled = true;

  function caption(text) {
    if (captions.textContent === text) return;
    captions.textContent = text;
    captions.hidden = !text || !enabled;
  }

  function line(role, text) {
    const row = document.createElement("p");
    const name = document.createElement("b");
    name.textContent = role;
    const content = document.createElement("span");
    content.textContent = text;
    row.append(name, content);
    log.append(row);
    return content;
  }

  function begin(text) {
    clearTimeout(hideTimer);
    caption("你 · " + text);
    line("你 · 语音", text);
    response = line("AvatarRT", "");
    download.disabled = false;
    log.scrollTop = log.scrollHeight;
  }

  function append(text) {
    const follow = log.scrollHeight - log.scrollTop - log.clientHeight < 36;
    response.append(text);
    if (follow) log.scrollTop = log.scrollHeight;
  }

  function end(reason) {
    if (!response) return;
    if (reason) {
      const note = document.createElement("small");
      note.textContent = reason;
      response.after(note);
      caption("");
    } else {
      hideTimer = setTimeout(() => caption(""), 1600);
    }
    response = null;
  }

  toggle.onclick = () => {
    enabled = !enabled;
    toggle.setAttribute("aria-pressed", String(enabled));
    captions.hidden = !enabled || !captions.textContent;
  };
  document.getElementById("show-chat").onclick = () => {
    panel.showModal();
    log.scrollTop = log.scrollHeight;
  };
  document.getElementById("close-chat").onclick = () => panel.close();
  download.onclick = () => {
    const rows = Array.from(log.children, row =>
      Array.from(row.children, item => item.textContent).filter(Boolean).join("\n"));
    const file = new Blob(["\uFEFF", rows.join("\n\n")], {type: "text/plain;charset=utf-8"});
    const link = document.createElement("a");
    link.href = URL.createObjectURL(file);
    link.download = "AvatarRT-对话记录.txt";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  };

  function clear() {
    clearTimeout(hideTimer);
    caption("");
    log.replaceChildren();
    download.disabled = true;
  }

  return {begin, append, end, caption, clear};
}
