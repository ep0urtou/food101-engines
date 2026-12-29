const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { chromium } = require("playwright");
const root = path.resolve(__dirname, "..");
const site = process.env.PROFILE_SITE
  ? path.resolve(process.env.PROFILE_SITE)
  : root;

async function test() {
  const server = await require(path.join(site, "tests/serve.cjs"))();
  const browser = await chromium.launch({ channel: "chrome" });
  fs.mkdirSync(path.join(site, "qa"), { recursive: true });
  try {
    for (const width of [1366, 390, 320, 768]) {
      const page = await browser.newPage({
        viewport: { width, height: 900 },
        reducedMotion: "reduce",
      });
      const errors = [];
      page.on("pageerror", (err) => errors.push(err.message));
      const shot = async (label) =>
        page.screenshot({
          path: path.join(site, "qa", "layers-" + width + "-" + label + ".png"),
        });
      let downloads = 0;
      page.on("request", (r) => {
        if (r.url().endsWith("profile.wasm")) downloads++;
      });
      await page.goto(server.url);
      await page.evaluate(() => document.fonts.ready);
      await shot("initial");
      const button = page.locator("#profile-action");
      const status = page.locator("#profile-status");
      const open = async () => {
        await button.focus();
        await page.keyboard.press("Enter");
        await page.waitForSelector(
          ".stage, #profile-action[aria-expanded=false]",
          { timeout: 10000 },
        );
        assert.equal(
          await page.locator(".stage").count(),
          9,
          await status.textContent(),
        );
        assert.equal(
          await page.locator(".stage[aria-pressed=true]").count(),
          1,
        );
      };
      if (width === 1366) {
        await page.click("#go");
        await page.waitForSelector("#results:not([hidden])");
        assert.equal(downloads, 0);
        assert.equal(await page.textContent("#dish"), "Pizza");
      }
      await open();
      await shot("open");
      const overflow = await page.evaluate(() =>
        Array.from(
          document.querySelectorAll(
            "#profile button,#profile span,#profile h3,#profile h4",
          ),
        )
          .filter((el) => el.offsetWidth && el.scrollWidth > el.offsetWidth + 2)
          .map((el) => el.textContent),
      );
      console.log(
        width,
        await page.textContent(".profile-report"),
        "overflow",
        overflow,
      );
      assert.deepEqual(overflow, []);
      assert.ok(
        await page.evaluate(
          () => document.documentElement.scrollWidth <= innerWidth,
        ),
      );
      assert.ok(
        await page
          .locator(".stage .op-meter")
          .first()
          .evaluate((e) => e.clientWidth > 0),
      );
      if (width === 390) {
        const tile = page.locator(".stage").nth(3);
        await tile.focus();
        await page.keyboard.press("Enter");
        assert.ok(
          await page
            .locator(".stage-detail h3")
            .evaluate(
              (e) =>
                e === document.activeElement &&
                e.getBoundingClientRect().top >= 0,
            ),
        );
        await page.keyboard.press("Tab");
        await page.keyboard.press("Enter");
        assert.ok(
          await tile.evaluate(
            (e) =>
              e === document.activeElement &&
              e.getBoundingClientRect().top >= 0,
          ),
        );
      }
      let count = 0;
      for (const btn of await page.locator(".stage").all()) {
        await btn.click();
        count += await page.locator(".op-line").count();
        assert.equal(await btn.getAttribute("aria-pressed"), "true");
        assert.ok(
          await page.evaluate(
            () => document.documentElement.scrollWidth <= innerWidth,
          ),
        );
      }
      assert.equal(count, 178);
      if (width === 1366) {
        assert.equal(await page.textContent("#dish"), "Pizza");
        await page.click("#go");
        assert.equal(await button.isDisabled(), true);
        assert.ok(await page.isHidden("#profile-result"));
        await page.waitForSelector("#results:not([hidden])");
        await page.route("**/profile.wasm", (route) => route.abort());
        await button.click();
        await page.waitForFunction(() =>
          document
            .querySelector("#profile-action")
            .innerText.includes("Réessayer"),
        );
        await page.unroute("**/profile.wasm");
        await open();
        await button.click();
        await button.click();
        await button.click();
        assert.equal(await page.isHidden("#profile-result"), true);
      }
      if (width === 390) {
        await page.setInputFiles("#file", path.join(site, "dist/pizza.webp"));
        await page.waitForSelector("#reset:not([hidden])");
        assert.ok(await page.isHidden("#profile-result"));
        await open();
        await page.click("#reset");
        assert.ok(await page.isHidden("#profile-result"));
      }
      assert.deepEqual(errors, []);
      await page.close();
    }
  } finally {
    await browser.close();
    server.close();
  }
}
test().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
