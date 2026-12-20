const labels = {
  happy: "开心", sad: "悲伤", neutral: "平静", angry: "生气",
  surprise: "惊讶", fear: "害怕", disgust: "厌恶", contempt: "轻蔑",
};

export function phraseExpression(first, second, ratio, strength, neutral = 0) {
  if (!first) return {emotion: "neutral", strength: 0};
  if (!second || first === second) return {emotion: first, strength};
  const mix = {[first]: (100 - ratio - neutral) / 100, [second]: ratio / 100};
  if (neutral) mix.neutral = neutral / 100;
  return {mix, strength};
}

export function setupExpressions(tags) {
  const section = document.getElementById("expression-setting");
  const list = document.getElementById("expressions");
  const add = document.getElementById("add-expression");
  const remove = document.getElementById("remove-expression");
  section.hidden = true;
  list.replaceChildren();
  if (!Array.isArray(tags) || !tags.includes("neutral")) return;
  section.hidden = false;
  const rows = [];

  function updateButtons() {
    add.disabled = rows.length >= 8;
    remove.disabled = rows.length <= 1;
  }

  function append() {
    const template = document.getElementById("expression-template");
    const row = template.content.firstElementChild.cloneNode(true);
    row.querySelector("legend").textContent = "第 " + (rows.length + 1) + " 段";
    const first = row.querySelector(".emotion");
    const second = row.querySelector(".secondary");
    const ratio = row.querySelector(".ratio input");
    const neutral = row.querySelector(".neutral-share input");
    const composition = row.querySelector(".composition");
    const strength = row.querySelector(".strength input");
    for (const tag of tags) {
      if (!Object.hasOwn(labels, tag)) continue;
      first.add(new Option(labels[tag], tag));
      second.add(new Option(labels[tag], tag));
    }

    function update() {
      second.disabled = !first.value;
      if (!first.value || first.value === second.value) second.value = "";
      for (const option of second.options) option.disabled = !!first.value && option.value === first.value;
      ratio.parentElement.hidden = composition.hidden = !second.value;
      neutral.parentElement.hidden = !second.value || [first.value, second.value].includes("neutral");
      if (neutral.parentElement.hidden) neutral.value = "0";
      neutral.max = String(100 - ratio.valueAsNumber);
      strength.parentElement.hidden = !first.value;
      row.querySelector(".ratio span").textContent = (labels[second.value] || "混合表情") + "占比";
      row.querySelector(".ratio b").textContent = ratio.value + "%";
      row.querySelector(".neutral-share b").textContent = neutral.value + "%";
      row.querySelector(".strength b").textContent = strength.value + " / 16";
      if (second.value) {
        composition.textContent = Object.entries(read().mix)
          .map(([tag, share]) => labels[tag] + " " + Math.round(share * 100) + "%").join(" · ");
      }
    }

    function read() {
      return phraseExpression(first.value, second.value, ratio.valueAsNumber, strength.valueAsNumber / 16,
        neutral.valueAsNumber);
    }

    row.oninput = update;
    update();
    list.append(row);
    rows.push(read);
    updateButtons();
    if (rows.length > 1) first.focus();
  }

  add.onclick = append;
  remove.onclick = () => {
    list.lastElementChild.remove();
    rows.pop();
    updateButtons();
    if (remove.disabled) add.focus();
  };
  append();
  return () => rows.map(read => read());
}
