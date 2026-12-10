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
    const {items, backend, active, next} = await api("/api/avatars");
    if (!panel.open) return;
    const rows = [];
    let pending = false;
    for (const item of items) {
      const row = document.createElement("article");
      const image = document.createElement("img");
      image.src = item.preview;
      image.alt = item.name;
      const label = document.createElement("div");
      const state = item.backends[backend];
      const status = {ready:"已就绪", queued:backend === "wav2lip" ? "等待上一个准备任务" : "等待 GPU 空闲，通话中请先挂断", running:"正在准备素材",
                      unprepared:"待准备", failed:item.error};
      label.textContent = [item.name, backend, item.progress ? `${item.progress.stage} ${item.progress.done}/${item.progress.total}` : status[state], active === item.id && "当前人物",
                           next === item.id && "下次使用"].filter(Boolean).join(" · ");
      row.append(image, label);
      if (state === "queued" || state === "running") pending = true;
      else if (state !== "ready" || next !== item.id) {
        const button = document.createElement("button");
        button.textContent = state === "ready" ? "下次通话使用" : state === "failed" ? "重试准备" : "准备";
        button.onclick = async () => {
          button.disabled = true;
          try {
            if (state === "ready") await api("/api/avatars/next", json("PUT", {id:item.id}));
            else await api("/api/avatars/" + item.id + "/prepare", json("POST", {backend}));
            await refresh();
          } catch (error) { notice.textContent = error.message; button.disabled = false; }
        };
        row.append(button);
      }
      rows.push(row);
    }
    byId("avatars").replaceChildren(...rows);
    if (pending) timer = setTimeout(refresh, 1000);
  } catch (error) { notice.textContent = error.message; }
}

byId("open-library").onclick = () => { panel.showModal(); refresh(); };
byId("close-library").onclick = () => panel.close();
panel.onclose = () => clearTimeout(timer);
byId("import-avatar").onsubmit = async event => {
  event.preventDefault();
  const form = event.target;
  const button = form.querySelector("button");
  button.disabled = true;
  notice.textContent = "正在导入并检查视频…";
  try {
    await api("/api/avatars", {method:"POST", body:new FormData(form)});
    form.reset();
    notice.textContent = "已导入";
    await refresh();
  } catch (error) { notice.textContent = error.message; }
  finally { button.disabled = false; }
};
