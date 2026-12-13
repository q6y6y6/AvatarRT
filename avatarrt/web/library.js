import { callId, selectPortrait } from "./app.js";

const byId = id => document.getElementById(id);
const panel = byId("library");
const notice = byId("library-status");
const list = byId("avatars");
const retry = byId("retry-library");
const form = byId("import-avatar");
const fileInput = form.elements.video;
const editor = byId("avatar-editor");
const rename = byId("rename-avatar");
const editStatus = byId("edit-status");
let timer, revision = 0;

async function api(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) throw new Error(await response.text() || "人物服务暂不可用");
  return response.json();
}

function json(method, data) {
  return {method, headers: {"Content-Type": "application/json"}, body: JSON.stringify(data)};
}

function stopPolling() {
  clearTimeout(timer);
  revision++;
}

async function choose(item, backend, ready) {
  stopPolling();
  const selectingCall = callId;
  list.inert = true;
  let failure;
  try {
    if (ready) await api("api/avatars/next", json("PUT", {id: item.id}));
    else await api("api/avatars/" + item.id + "/prepare", json("POST", {backend}));
  } catch (error) {
    failure = error;
  }
  // A slow request must not hang up or unlock the controls of a newer call.
  if (callId !== selectingCall) return;
  list.inert = false;
  if (ready && !failure) {
    panel.close();
    selectPortrait(item);
    return;
  }
  notice.textContent = failure?.message ?? "";
  await refresh();
}

function edit(item, active) {
  stopPolling();
  const input = rename.elements.name;
  input.value = item.name;
  byId("remove-avatar").hidden = !item.deletable;
  byId("avatar-protection").hidden = item.deletable;
  byId("delete-target").textContent = item.name;

  function confirmDelete(removing) {
    editStatus.textContent = "";
    byId("avatar-editor-title").textContent = removing ? "确认删除人物" : "管理人物";
    rename.hidden = removing;
    byId("delete-avatar").hidden = !removing;
    (removing ? byId("cancel-delete") : input).focus();
  }

  async function save(options) {
    editor.inert = true;
    try {
      const result = await api("api/avatars/" + item.id, options);
      const label = byId("current-avatar");
      const shown = label.dataset.id ? label.dataset.id === item.id : active;
      if (result.name && shown && byId("call-ended").hidden) {
        label.textContent = label.title = result.name;
      }
      notice.textContent = result.name ? "已重命名为「" + result.name + "」" : "已删除「" + item.name + "」";
      editor.close();
    } catch (error) {
      editStatus.textContent = error.message;
    } finally {
      editor.inert = false;
    }
  }

  rename.onsubmit = event => {
    event.preventDefault();
    input.value = input.value.trim();
    if (rename.reportValidity()) void save(json("PATCH", {name: input.value}));
  };
  byId("remove-avatar").onclick = () => confirmDelete(true);
  byId("cancel-delete").onclick = () => confirmDelete(false);
  byId("confirm-delete").onclick = () => save({method: "DELETE"});
  editor.showModal();
  confirmDelete(false);
  input.select();
}

byId("close-editor").onclick = () => editor.close();
editor.oncancel = event => {
  if (editor.inert) event.preventDefault();
};
editor.onclose = () => refresh();

function avatarRow(item, backend, selected, active) {
  const state = item.backends[backend];
  const ready = state === "ready";
  const row = document.createElement("article");
  const summary = document.createElement(ready ? "button" : "div");
  summary.className = "avatar-summary";
  const image = document.createElement("img");
  // Worker previews start at /api/avatars; resolve them under the public page mount.
  image.src = item.preview.replace(/^\//, "");
  image.alt = "";
  const label = document.createElement("span");
  const name = document.createElement("strong");
  name.textContent = item.name;
  const progress = document.createElement("small");
  const status = {
    ready: selected ? "已选中" : "已就绪",
    queued: backend === "wav2lip" ? "等待上一个准备任务" : "等待 GPU 空闲，通话中请先挂断",
    running: "正在准备素材",
    unprepared: "待准备",
    failed: item.error,
  };
  const step = item.progress;
  progress.textContent = backend + " · " + (step ? step.stage + " " + step.done + "/" + step.total : status[state]);
  label.append(name, progress);
  summary.append(image, label);
  row.append(summary);
  if (typeof item.deletable === "boolean") {
    const manage = document.createElement("button");
    manage.id = "manage-" + item.id;
    manage.textContent = "管理";
    manage.setAttribute("aria-label", "管理「" + item.name + "」");
    manage.onclick = () => edit(item, active);
    row.append(manage);
  }
  if (state === "queued" || state === "running") return row;
  const button = ready ? summary : document.createElement("button");
  button.dataset.avatar = item.id;
  if (ready) {
    button.setAttribute("aria-pressed", String(selected));
    button.title = item.name;
  } else {
    button.className = "prepare";
    button.textContent = state === "failed" ? "重试准备" : "准备";
    row.append(button);
  }
  button.onclick = () => ready && selected ? panel.close() : choose(item, backend, ready);
  return row;
}

async function refresh() {
  stopPolling();
  if (!panel.open || editor.open) return;
  const request = revision;
  retry.hidden = true;
  try {
    const {items, backend, next, active} = await api("api/avatars");
    if (request !== revision || !panel.open) return;
    const focused = list.contains(document.activeElement) ? document.activeElement : null;
    list.replaceChildren(...items.map(item => avatarRow(item, backend, next === item.id, active === item.id)));
    if (focused) {
      const button = focused.id ? byId(focused.id) :
        Array.from(list.querySelectorAll("[data-avatar]")).find(item => item.dataset.avatar === focused.dataset.avatar);
      (button ?? byId("close-library")).focus({preventScroll: true});
    }
    if (items.some(item => ["queued", "running"].includes(item.backends[backend]))) {
      timer = setTimeout(refresh, 1000);
    }
  } catch (error) {
    if (request !== revision) return;
    notice.textContent = "人物库加载失败，请重试。" + error.message;
    retry.hidden = false;
  }
}

byId("open-library").onclick = () => {
  list.replaceChildren();
  if (!form.elements.name.disabled) notice.textContent = "";
  panel.showModal();
  refresh();
};
byId("close-library").onclick = () => panel.close();
panel.onclose = stopPolling;
retry.onclick = () => {
  notice.textContent = "";
  refresh();
};
form.onsubmit = event => {
  event.preventDefault();
  form.elements.name.value = form.elements.name.value.trim();
  if (form.reportValidity()) fileInput.click();
};
fileInput.onchange = async () => {
  const file = fileInput.files[0];
  if (!file) return;
  if (!file.size || file.size > 128 * 1024 * 1024) {
    notice.textContent = "请选择非空且不超过 128 MiB 的 MP4";
    fileInput.value = "";
    return;
  }
  const body = new FormData(form);
  const button = form.querySelector("button");
  button.disabled = form.elements.name.disabled = true;
  notice.textContent = "正在导入并检查视频…";
  try {
    const item = await api("api/avatars", {method: "POST", body});
    form.reset();
    notice.textContent = "已导入「" + item.name + "」";
    await refresh();
  } catch (error) {
    notice.textContent = error.message;
  } finally {
    fileInput.value = "";
    button.disabled = form.elements.name.disabled = false;
  }
};
