const assert = require("node:assert/strict"),
  path = require("node:path"),
  fs = require("node:fs");
const { chromium } = require("playwright");
const root = path.resolve(__dirname, "..");
const { createHash } = require("node:crypto");
async function test() {
  const mode = process.argv[2] || "cpu",
    publicSite = process.argv[3];
  const server = publicSite
    ? { url: publicSite, close() {} }
    : await require("./serve.cjs")();
  const browser = await chromium.launch({
    channel: "chrome",
    args: [
      "--enable-gpu",
      "--use-fake-ui-for-media-stream",
      "--use-fake-device-for-media-stream",
    ],
  });
  try {
    const cases =
      mode === "gpu" ? ["gpu", "loss"] : ["desktop", "mobile", "small"];
    for (const kind of cases) {
      const [width, height] =
        kind === "mobile"
          ? [390, 844]
          : kind === "small"
            ? [320, 700]
            : [1440, 900];
      const page = await browser.newPage({
        viewport: { width, height },
        deviceScaleFactor: kind === "mobile" ? 2 : 1,
        reducedMotion: kind === "small" ? "reduce" : "no-preference",
        permissions: ["camera", "clipboard-read", "clipboard-write"],
      });
      await page.addInitScript(() =>
        Object.defineProperty(navigator, "clipboard", {
          value: {
            writeText: async (t) => {
              window.copied = t;
            },
            readText: async () => window.copied,
          },
        }),
      );
      const errors = [],
        requested = [];
      page.on("pageerror", (e) => errors.push(e.message));
      page.on("console", (m) => {
        if (m.type() === "error") errors.push(m.text());
      });
      page.on("request", (r) => requested.push(r.url()));
      page.on("response", (r) => {
        if (r.status() >= 400) errors.push(r.status() + " " + r.url());
      });
      if ((!publicSite && mode === "cpu") || kind === "loss") {
        await page.route("**/gpu.mjs", async (route) => {
          const response = await route.fetch();
          const code = await response.text();
          const before =
            kind === "loss"
              ? 'const original=GPUAdapter.prototype.requestDevice; GPUAdapter.prototype.requestDevice=async function(...args){const d=await original.apply(this,args);let n=0;const submit=d.queue.submit.bind(d.queue);d.queue.submit=(...cmd)=>{if(++n===17){d.destroy();throw Error("simulated device loss");}return submit(...cmd);};return d;};'
              : 'Object.defineProperty(navigator,"gpu",{value:undefined});';
          await route.fulfill({ response, body: before + "\n" + code });
        });
      }
      const tag = (publicSite ? "public-" : "") + kind;
      const shot = async (n) => {
        await page.evaluate(() => document.fonts.ready);
        await page.waitForTimeout(380);
        await page.screenshot({
          path: path.join(root, "qa", tag + n + ".png"),
          fullPage: true,
        });
        assert.ok(
          await page.evaluate(
            () => document.documentElement.scrollWidth <= innerWidth,
          ),
        );
      };
      await page.goto(server.url);
      await shot("");
      await page.focus("#howto");
      await page.keyboard.press("Enter");
      await page.waitForSelector("#method[open]");
      await page.keyboard.press("Escape");
      await page.click("#go");
      await page.click("#go");
      await page.waitForSelector("body:not(.busy)");
      async function race() {
        await page.click("#go");
        await page.waitForSelector(
          "#results:not([hidden]),#error:not([hidden])",
          { timeout: 30000 },
        );
        assert.ok(
          await page.isHidden("#error"),
          (await page.textContent("#error")) + " " + errors,
        );
        return page.locator("tbody tr").count();
      }
      const count = await race();
      console.log(
        tag,
        count,
        await page.textContent("#dish"),
        await page.textContent("#verdict"),
        await page.textContent("#kernel"),
      );
      assert.equal(await page.textContent("#dish"), "Pizza");
      if (kind === "gpu") assert.equal(count, 4);
      if (kind === "loss" || (!publicSite && kind !== "gpu")) {
        assert.equal(count, 3);
        assert.doesNotMatch(await page.textContent("tbody"), /WebGPU/);
        assert.match(
          await page.textContent("#kernel"),
          /Comparaison sur CPU uniquement/,
        );
        assert.match(await page.textContent("#verdict"), /WebGPU indisponible/);
      }
      const board = await page.locator("tbody tr").evaluateAll((rows) =>
        rows.map((tr) => ({
          name: tr.cells[0].textContent,
          ms: tr.cells[2].textContent,
          link: tr.querySelector("a").href,
        })),
      );
      const podium = await page.locator("#podium li").evaluateAll((items) =>
        items.map((li) => ({
          rank: li.value,
          name: li.querySelector(".entrant").textContent,
          ms: li.querySelector(".median").textContent,
        })),
      );
      const repo = "https://github.com/ep0urtou/food101-engines";
      assert.equal(await page.getAttribute("#sources", "href"), repo);
      assert.equal(
        await page
          .locator('#results a[target="_blank"][rel~="noopener"]')
          .count(),
        count + 1,
      );
      const folders = {
        "C compilé en WASM": "c",
        "WASM adaptatif": "adaptive",
        "WASM direct": "direct",
        WebGPU: "webgpu",
      };
      let rank = 0;
      const lines = board.map(({ name, ms, link }, i) => {
        assert.equal(link, repo + "/tree/main/engines/" + folders[name]);
        if (i)
          assert.ok(
            Number(ms.replace(",", ".")) >=
              Number(board[i - 1].ms.replace(",", ".")),
          );
        if (ms !== board[i - 1]?.ms) rank = i + 1;
        return { rank, name, ms: ms + " ms" };
      });
      assert.deepEqual(
        podium,
        lines.filter((x) => x.rank <= 3),
      );
      await page.focus("#jump");
      await page.keyboard.press("Enter");
      await page.waitForFunction(() => document.activeElement.id === "chrono");
      await page.keyboard.press("Tab");
      assert.equal(
        await page.evaluate(() => document.activeElement.id),
        "copy",
      );
      await page.evaluate(() => document.activeElement.blur());
      await shot("-results");
      assert.ok(
        await page
          .locator("thead th:not(:first-child)")
          .evaluateAll((cells) =>
            cells.every((cell) => cell.textContent.includes("(ms)")),
          ),
      );
      assert.ok(
        await page.locator("tbody td:not(:first-child)").evaluateAll((cells) =>
          cells.every((cell) => {
            const r = document.createRange();
            r.selectNodeContents(cell);
            return r.getClientRects().length === 1;
          }),
        ),
      );
      await page.click("#copy");
      await page.waitForFunction(() =>
        document.querySelector("#copy").textContent.includes("copiés"),
      );
      const copied = await page.evaluate(() => navigator.clipboard.readText());
      assert.deepEqual(
        copied.split("\n").slice(1, count + 1),
        lines.map((x) => x.rank + ". " + x.name + " · " + x.ms),
      );
      await page.click("#go");
      assert.ok(await page.isHidden("#results"));
      await page.waitForSelector("#results:not([hidden])", { timeout: 30000 });
      assert.equal(await page.locator("tbody tr").count(), count);
      assert.ok((await page.locator("#podium li").count()) <= count);
      if (kind === "desktop" || kind === "gpu") {
        const blank = await page.evaluate(() => {
          let c = document.createElement("canvas");
          c.width = c.height = 224;
          return c.toDataURL().split(",")[1];
        });
        await page.setInputFiles("#file", {
          name: "void.png",
          mimeType: "image/png",
          buffer: Buffer.from(blank, "base64"),
        });
        await page.waitForSelector("#reset:not([hidden])");
        await race();
        assert.equal(await page.textContent("#dish"), "Je ne sais pas");
        await page.click("#reset");
        await page.waitForSelector("#reset", { state: "hidden" });
        await page.click("#photo");
        await page.waitForSelector("#capture:enabled", { timeout: 6000 });
        await page.click("#capture");
        await page.waitForSelector("#reset:not([hidden])");
        assert.equal(
          await page.evaluate(() => document.querySelector("video").srcObject),
          null,
        );
      }
      if (kind === "small") {
        await page.evaluate(async () => {
          const { showStandings } = await import("./results.mjs");
          showStandings(
            ["adaptive", "direct", "c", "gpu"].map((id, i) => ({
              id,
              median: i < 2 ? 6.24 : 7.15,
              first: 12,
              p90: 8,
            })),
            "",
          );
        });
        assert.deepEqual(
          await page
            .locator("#podium li")
            .evaluateAll((items) => items.map((x) => x.value)),
          [1, 1, 3, 3],
        );
        await shot("-ties-fixture");
      }
      if (publicSite && kind === "desktop") {
        for (const name of [
          "adaptive.wasm",
          "direct.wasm",
          "c.wasm",
          "index.html",
        ]) {
          const response = await page.request.get(
            server.url + (name === "index.html" ? "" : name),
          );
          assert.ok(response.ok());
          const hash = (data) =>
            createHash("sha256").update(data).digest("hex");
          assert.equal(
            hash(await response.body()),
            hash(fs.readFileSync(path.join(root, "dist", name))),
          );
        }
      }
      assert.ok(
        !requested.some(
          (u) => u.startsWith("http") && !u.startsWith(server.url),
        ),
        requested.join(","),
      );
      assert.deepEqual(errors, []);
      await page.close();
    }
  } finally {
    await browser.close();
    server.close();
  }
}
test().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
