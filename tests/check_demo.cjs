const assert = require("node:assert/strict");
const test = require("node:test");
const { pathToFileURL } = require("node:url");
const { chromium, webkit } = require("playwright");

for (const engine of [chromium, webkit]) {
  test(`${engine.name()} returns to an answer after browsing examples and forgets it on clear`, async (t) => {
    const browser = await engine.launch();
    t.after(() => browser.close());
    const page = await browser.newPage({ viewport: { width: 320, height: 650 } });
    page.setDefaultTimeout(4000);
    const external = [];
    await page.route(/^https?:/, (route) => {
      external.push(route.request().method());
      return route.abort();
    });
    const url = pathToFileURL("docs/demo.html").href;
    await page.goto(url);
    const first = page.getByLabel("回答 A", { exact: true });
    const second = page.getByLabel("回答 B", { exact: true });
    const back = page.getByRole("button", { name: "入力に戻る" });
    const answer = "  今はまだ決められません。 ";
    await first.fill(answer);
    await second.fill("");
    await page.locator("#next").click();
    await page.locator("#prev").click();
    assert.ok(await back.isVisible());
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 320);
    await back.press("Enter");
    assert.equal(await first.inputValue(), answer);
    assert.equal(await second.inputValue(), "");
    assert.ok(await first.evaluate((field) => field === document.activeElement));
    assert.equal(await page.locator("#visual").isVisible(), false);
    assert.ok(await page.locator("#run").isVisible());
    await page.locator("#preset").selectOption("3");
    assert.ok(await back.isVisible());
    await page.locator("#clear").click();
    assert.equal(await back.isVisible(), false);
    await page.locator("#prev").click();
    assert.equal(await back.isVisible(), false);
    const example = await first.inputValue();
    await second.fill("");
    await page.locator("#next").click();
    assert.ok(await back.isVisible());
    await back.click();
    assert.equal(await first.inputValue(), example);
    assert.equal(await second.inputValue(), "");
    assert.ok(await page.locator("#metric-a").isVisible());
    assert.ok(await page.locator("#metric-b").isHidden());

    await page.locator("#next").click();
    const another = await second.inputValue();
    await back.click();
    await second.fill(another);
    await page.locator("#next").click();
    await page.locator("#swap").click();
    await back.click();
    assert.equal(await first.inputValue(), example);
    assert.equal(await second.inputValue(), another);
    assert.ok(await page.locator("#metric-b").isVisible());
    assert.deepEqual(external, []);
    assert.equal(page.url(), url);
  });
}
