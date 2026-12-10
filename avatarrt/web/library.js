import { selectPortrait } from "./app.js";

const byId = id => document.getElementById(id);
const panel = byId("library");
const notice = byId("library-status");
let timer;

async function api(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) throw new Error(await response.text());
  return response.json();
}

function json(method, data) {
  return {method, headers: {"Content-Type": "application/json"}, body: JSON.stringify(data)};
}

async function refresh() {
  clearTimeout(timer);
  try {
    const {items, backend, next} = await api("/api/avatars");
    if (!panel.open) return;
    const rows = [];
    let pending = false;
    for (const item of items) {
      const state = item.backends[backend];
      const row = document.createElement(state === "ready" ? "button" : "article");
      const image = document.createElement("img");
      image.src = item.preview;
      image.alt = "";
      const label = document.createElement("span");
      const status = {ready:"已就绪", queued:backend === "wav2lip" ? "等待上一个准备任务" : "等待 GPU 空闲，通话中请先挂断", running:"正在准备素材",
                      unprepared:"待准备", failed:item.error};
      label.textContent = [item.name, backend, item.progress ? `${item.progress.stage} ${item.progress.done}/${item.progress.total}` : status[state]].filter(Boolean).join(" · ");
      row.append(image, label);
      if (state === "queued" || state === "running") {
        pending = true;
      } else {
        const ready = state === "ready";
        const button = ready ? row : document.createElement("button");
        if (ready) {
          button.setAttribute("aria-pressed", String(next === item.id));
          button.title = item.name;
        } else {
          button.textContent = state === "failed" ? "重试准备" : "准备";
          row.append(button);
        }
        button.onclick = async () => {
          if (ready && next === item.id) {
            panel.close();
            return;
          }
          button.disabled = true;
          try {
            if (ready) {
              byId("avatars").inert = true;
              await api("/api/avatars/next", json("PUT", {id:item.id}));
              panel.close();
              selectPortrait(item);
              return;
            } else {
              await api("/api/avatars/" + item.id + "/prepare", json("POST", {backend}));
            }
            await refresh();
          } catch (error) { notice.textContent = error.message; button.disabled = false; }
          finally { if (ready) byId("avatars").inert = false; }
        };
      }
      rows.push(row);
    }
    byId("avatars").replaceChildren(...rows);
    if (pending) timer = setTimeout(refresh, 1000);
  } catch (error) { notice.textContent = error.message; }
}

byId("open-library").onclick = () => {
  byId("avatars").replaceChildren();
  panel.showModal();
  refresh();
};
byId("close-library").onclick = () => panel.close();
panel.onclose = () => clearTimeout(timer);
const form = byId("import-avatar");
const fileInput = form.elements.video;
form.onsubmit = event => {
  event.preventDefault();
  fileInput.click();
};
fileInput.onchange = async () => {
  if (!fileInput.files.length) return;
  const button = form.querySelector("button");
  button.disabled = true;
  notice.textContent = "正在导入并检查视频…";
  try {
    await api("/api/avatars", {method:"POST", body:new FormData(form)});
    form.reset();
    notice.textContent = "已导入";
    await refresh();
  } catch (error) { notice.textContent = error.message; }
  finally { fileInput.value = ""; button.disabled = false; }
};
