// The preview and service probes must not reserve a gateway session.
function probe(path) {
  return fetch(path, {cache: "no-store", signal: AbortSignal.timeout(3000)});
}

export async function loadCapabilities() {
  try {
    const response = await probe("api/capabilities");
    if (response.status === 404) return null;
    if (response.ok) return (await response.json()) ?? {};
  } catch {
    // A failed probe must not reveal disabled management controls.
  }
  return {};
}

const capacityLimit = {full: true, title: "通话名额已满", detail: "请先结束其他通话，或稍后再试"};

export async function checkAvailability() {
  try {
    const response = await probe("ready");
    if (response.status === 404) return;
    const {ready, services, sessions, max_sessions: limit} = await response.json();
    if (Number.isInteger(limit) && limit > 0 && Number.isInteger(sessions) && sessions >= limit) return capacityLimit;
    if (ready === false) {
      const names = {dialogue: "对话", speech: "语音合成", avatar: "人物"};
      const failed = Object.keys(names).filter(key => services?.[key] === false);
      const service = failed.length === 1 ? names[failed[0]] + "服务" : "服务";
      return {title: "未确认" + service + "就绪"};
    }
    if (response.ok && ready === true) return;
  } catch {
    // A missing or unreachable health endpoint is not proof that calls are unavailable.
  }
  return {title: "服务状态未确认"};
}

export function disconnectReason({code, reason}) {
  if (code === 1013) {
    if (reason === "Slow client") return {title: "连接过慢", detail: "请检查网络后重新连接"};
    if (reason === "Session limit reached") return capacityLimit;
    if (reason === "Portrait busy") {
      return {title: "人物服务繁忙", detail: "正在准备人物，或其他通话仍在使用原人物，请稍后重试"};
    }
    return {title: "服务繁忙", detail: "请稍后重试"};
  }
  if (code === 1011) return {title: "人物服务已断开", detail: "请等待服务恢复后重连"};
  return {title: "连接已断开", detail: "请检查网络与服务后重试"};
}

export async function previewPortrait(selected) {
  if (selected) return {item: selected, path: selected.preview.replace(/^\//, "")};
  const idle = "avatar/idle.jpg";
  try {
    const response = await probe("api/avatars");
    if (response.ok) {
      const {items, active, next} = await response.json();
      const item = items.find(person => person.id === next);
      // idle.jpg still belongs to the previous portrait until the next call starts.
      if (item) return {item, path: active === next ? idle : item.preview.replace(/^\//, "")};
    }
  } catch {
    // The renderer may expose an idle frame without a portrait library.
  }
  return {path: idle};
}
