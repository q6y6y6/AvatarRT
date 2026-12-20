// Driven by browser_call.py. Only the microphone device and model services are synthetic.
const assert = require("node:assert/strict");
const {setTimeout: delay} = require("node:timers/promises");
const {chromium} = require("playwright-core");

async function call(browser, url) {
  const page = await browser.newPage();
  page.setDefaultTimeout(10_000);
  const errors = [], sockets = [];
  page.on("pageerror", error => errors.push(error));
  page.on("websocket", socket => sockets.push(socket));
  const permissions = list => page.context().grantPermissions(list, {origin: new URL(url).origin});
  const seeColor = channel => page.waitForFunction(i => {
    const canvas = document.querySelector("#avatar-frame");
    return canvas.getContext("2d").getImageData(1, 1, 1, 1).data[i] > 200;
  }, channel);

  async function expectMetric(name, value) {
    const line = `avatarrt_${name} ${value}`;
    for (let attempt = 0; attempt < 80; attempt++) {
      const response = await page.request.get(url + "metrics");
      if ((await response.text()).split("\n").includes(line)) return;
      await delay(100);
    }
    assert.fail(`Timed out waiting for ${line}`);
  }

  await permissions([]);
  await page.goto(url);
  await seeColor(0); // Decoded red preview, before permission or session allocation.
  await page.locator("#mic-status").filter({hasText: "站点设置"}).waitFor();
  assert.equal(sockets.length, 0);
  await expectMetric("sessions", 0);

  await page.locator("#show-settings").click();
  const strength = page.locator(".strength input");
  for (const [tag, value] of Object.entries({fear: 8, disgust: 8, angry: 16, surprise: 16,
    neutral: 16, contempt: 12, sad: 12})) {
    await page.locator(".emotion").selectOption(tag);
    assert.equal(await strength.inputValue(), String(value));
    assert.match(await page.locator(".strength b").textContent(), /推荐/);
  }
  await strength.fill("0");
  assert.equal(await page.locator(".strength b").textContent(), "0 / 16");
  await page.locator(".secondary").selectOption("happy");
  assert.equal(await strength.inputValue(), "16");
  await page.locator(".secondary").selectOption("");
  assert.equal(await strength.inputValue(), "12");
  await page.locator(".emotion").selectOption("happy");
  assert.equal(await strength.inputValue(), "16");
  await page.locator(".secondary").selectOption("surprise");
  await page.locator(".neutral-share input").fill("50");
  await page.locator(".ratio input").fill("90");
  assert.equal(await page.locator(".neutral-share input").inputValue(), "10");
  await page.locator(".secondary").selectOption("neutral");
  assert.equal(await page.locator(".neutral-share").isVisible(), false);
  await page.locator(".secondary").selectOption("surprise");
  await page.locator(".ratio input").fill("30");
  await page.locator(".neutral-share input").fill("20");
  assert.equal(await page.locator(".composition").textContent(), "开心 50% · 惊讶 30% · 平静 20%");
  await strength.fill("8");
  await page.locator("#add-expression").click();
  assert.equal(await page.locator(".expression").count(), 2);
  await page.locator("#remove-expression").click();
  assert.equal(await page.locator(".expression").count(), 1);
  await page.locator("#add-expression").click();
  await page.locator(".emotion").last().selectOption("sad");
  await page.locator("#add-expression").click();
  await page.locator(".emotion").last().selectOption("fear");
  await strength.last().fill("0");
  const asks = [];
  page.on("websocket", socket => socket.on("framesent", ({payload}) => {
    if (typeof payload === "string") {
      const command = JSON.parse(payload);
      if (command.type === "ask") asks.push(command.expressions);
    }
  }));
  await page.locator("#close-settings").click();
  await permissions(["microphone"]);
  await page.getByRole("button", {name: "开启麦克风"}).click();
  await seeColor(1); // Green frames arrive only through the reply stream.
  assert.deepEqual(asks, [[
    {mix: {happy: .5, surprise: .3, neutral: .2}, strength: .5},
    {emotion: "sad"},
    {emotion: "fear", strength: 0},
  ]]);
  assert.equal(sockets.length, 1);
  assert.equal(new URL(sockets[0].url()).searchParams.get("media"), "binary");
  await expectMetric("sessions", 1);
  // Only an accepted playback receipt increments the gateway's completed-turn counter.
  await expectMetric("turns_played_total", 1);
  const mic = page.locator("#mic-toggle");
  assert.equal(await mic.getAttribute("aria-pressed"), "true");

  await page.getByRole("button", {name: "对话记录"}).click();
  const chat = page.getByRole("log");
  await chat.getByText("测试", {exact: true}).waitFor();
  await chat.getByText("收到测试", {exact: true}).waitFor();
  await page.locator("#close-chat").click();
  await page.getByRole("button", {name: "结束对话"}).click();
  await page.getByRole("heading", {name: "对话已结束"}).waitFor();
  await expectMetric("sessions", 0);
  assert.equal(await mic.getAttribute("aria-pressed"), "false");
  assert.deepEqual(errors, []);
}

(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROME,
    args: ["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream", "--disable-gpu"],
  });
  try {
    await call(browser, process.argv[2]);
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
