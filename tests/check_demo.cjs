const assert = require("node:assert/strict");
const test = require("node:test");
const { pathToFileURL } = require("node:url");
const { chromium, webkit } = require("playwright");

for (const engine of [chromium, webkit]) {
  test(`${engine.name()} compares a single match with the best six-sentence mean`, async (t) => {
    const browser = await engine.launch();
    t.after(() => browser.close());
    const page = await browser.newPage({ offline: true, viewport: { width: 320, height: 720 } });
    await page.goto(pathToFileURL("docs/demo.html").href + "#price");
    await page.locator("#bars button").nth(3).click();
    const compare = page.locator("#comparisons");
    await compare.getByRole("button", { name: /回答 B、最も近い1文、段階 2/ }).press("Enter");
    assert.match(await page.locator("#level-name").innerText(), /段階 2/);
    assert.match(await page.locator("td.b.closest").textContent(), /^0\.493/);
    const average = Number(await page.locator("tfoot .b").innerText());
    await compare.getByRole("button", { name: /回答 B、6文の平均が最大、段階 4/ }).click();
    assert.match(await page.locator("#level-name").innerText(), /段階 4/);
    assert.ok(Number(await page.locator("tfoot .b").innerText()) > average);
    assert.equal(await page.locator("#metric-b strong").innerText(), "4.23");
    await page.locator("#swap").click();
    assert.match(await compare.innerText(), /^A/);
    await page.locator("#a").fill("");
    assert.equal(await compare.innerText(), "");
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 320);
  });

  test(`${engine.name()} fits both scores and their difference with large text`, async (t) => {
    const browser = await engine.launch();
    t.after(() => browser.close());
    const page = await browser.newPage();
    await page.goto(pathToFileURL("docs/demo.html").href);
    await page.evaluate(() => (document.documentElement.style.fontSize = "200%"));
    for (const width of [1280, 720, 390, 320]) {
      await page.setViewportSize({ width, height: 720 });
      const fits = await page.evaluate(() => {
        const { left, right } = document.querySelector(".metrics").getBoundingClientRect();
        return [...document.querySelectorAll(".metrics strong")].every((score) => {
          const box = score.getBoundingClientRect();
          return box.width > 0 && box.left >= left - 1 && box.right <= right + 1;
        });
      });
      assert.ok(fits, `scores at ${width}px`);
      await page.locator("#power").press("Home");
      const separate = await page.locator("#bars .value").evaluateAll((labels) => {
        const boxes = labels.map((label) => label.getBoundingClientRect());
        return boxes.every((a, index) =>
          boxes.slice(index + 1).every((b) =>
            a.right <= b.left || b.right <= a.left || a.bottom <= b.top || b.bottom <= a.top
          )
        );
      });
      assert.ok(separate, `percentages at ${width}px`);
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1));
    }
    const columns = await page.locator("#bars .col").evaluateAll((items) =>
      items.map((item) => ({
        value: parseFloat(item.textContent),
        width: parseFloat(getComputedStyle(item, "::after").width),
      })),
    );
    assert.equal(columns.length, 10);
    assert.ok(columns.every(({ value, width }) => (value === 0 ? width === 0 : width > 0)));
    await page.locator("#next").click();
    await page.locator(".plot button").first().click();
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1));
    await page.goto(pathToFileURL("docs/index.html").href);
    await page.evaluate(() => (document.documentElement.style.fontSize = "200%"));
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1));
  });

  test(`${engine.name()} opens scoring notes on demand and labels draft deletion`, async (t) => {
    const browser = await engine.launch();
    t.after(() => browser.close());
    const page = await browser.newPage({ viewport: { width: 390, height: 844 } });
    const url = pathToFileURL("docs/demo.html").href;
    await page.goto(url);
    const method = page.locator("#method");
    assert.ok(await method.isHidden());
    assert.equal(await page.locator("#hint").innerText(), "");
    const answer = page.getByLabel("回答 A", { exact: true });
    await answer.fill("月500円なら使います。");
    assert.match(await page.locator("#network").innerText(), /163 MB/);
    assert.match(await page.locator("#hint").innerText(), /端末内/);
    await page.locator("#next").click();
    assert.equal(await page.locator("#clear").innerText(), "入力も消す");
    await answer.fill("例文を試しに編集");
    await page.getByRole("button", { name: "入力に戻る" }).click({ timeout: 2000 });
    assert.equal(await answer.inputValue(), "月500円なら使います。");
    await page.getByRole("link", { name: "計算方法" }).press("Enter");
    await method.waitFor({ timeout: 2500 });
    await page.locator("#try-failure").click();
    await page.locator("#restore").click();
    assert.equal(await answer.inputValue(), "月500円なら使います。");
    await page.locator("#prev").click();
    await answer.fill("");
    await page.getByLabel("回答 B", { exact: true }).fill("");
    assert.ok(await page.locator("#restore").isVisible());
    await page.locator("#clear").click();
    assert.ok(await page.locator("#restore").isHidden());
    await page.goto(url + "#method");
    await page.reload();
    await method.waitFor({ timeout: 2500 });
    await page.waitForFunction(() => {
      const rect = document.querySelector("#method").getBoundingClientRect();
      return rect.top < innerHeight && rect.bottom > 0;
    }, undefined, { timeout: 3000 });
  });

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
    await page.locator("#power").fill("7");
    await page.locator("#bars button").first().press("Enter");
    await page.locator("#preset").selectOption("2");
    await page.locator("#power").fill("18");
    const level = page.locator("#bars button").last();
    await level.press("Enter");
    assert.ok(await page.locator("#detail").evaluate((detail) => detail.open));
    await page.getByRole("button", { name: "グラフに戻る" }).press("Enter");
    assert.ok(await level.evaluate((button) => button === document.activeElement));
    await page.locator("#preset").selectOption("");
    assert.equal(await first.inputValue(), example);
    assert.equal(await second.inputValue(), another);
    assert.equal(await page.locator("#power").inputValue(), "7");
    assert.ok(await page.locator("#detail").evaluate((detail) => detail.open));
    assert.match(await page.locator("#level-name").textContent(), /段階 1/);
    await page.locator("#clear").click();
    await page.locator("#next").click();
    await page.locator("#preset").selectOption("");
    assert.equal(await first.inputValue(), "");
    assert.equal(await second.inputValue(), "");
    assert.ok(await first.evaluate((field) => document.activeElement === field));
    assert.ok(await page.locator("#power").isHidden());
    assert.ok(await page.locator("#clear").isHidden());

    const long = "使ってみたい。".repeat(17) + "🐾";
    await first.fill(long);
    assert.equal(await first.inputValue(), long);
    assert.equal(await first.getAttribute("aria-invalid"), null);
    await first.fill(long + "かも");
    assert.equal(await first.inputValue(), long + "かも");
    assert.equal(await first.getAttribute("aria-invalid"), "true");
    assert.match(await page.locator("#limit-a").textContent(), /2文字/);
    assert.ok(await page.locator("#run").isHidden());
    await page.locator("#swap").click();
    assert.equal(await second.getAttribute("aria-invalid"), "true");
    await second.fill(answer);
    assert.ok(await page.locator("#run").isVisible());
    assert.equal(await second.getAttribute("aria-invalid"), null);
    assert.deepEqual(external, []);
    assert.equal(page.url(), url);
  });
}

for (const engine of [chromium, webkit]) {
  test(`${engine.name()} demonstrates a reversal without altering the original scores`, async (t) => {
    const browser = await engine.launch();
    t.after(() => browser.close());
    const page = await browser.newPage({ offline: true, viewport: { width: 320, height: 700 } });
    page.setDefaultTimeout(4500);
    await page.goto(pathToFileURL("docs/demo.html").href + "#flip");
    const audit = page.locator("#flip");
    await audit.locator("select").waitFor();
    const after = page.locator("#probe-gap");
    assert.equal(await audit.locator("option").count(), 30);
    assert.match(await after.innerText(), /−0\.219/);
    const witness = page.locator("#witness");
    const original = await audit.locator("select").inputValue();
    assert.match(await page.locator("#sweep").textContent(), /逆転/);
    await witness.press("Enter");
    assert.equal(await page.locator("#power").inputValue(), "3");
    assert.equal(await audit.locator("select").inputValue(), original);
    await page.locator("#reset").click();
    const initial = await page.locator("#difference strong").innerText();
    await audit.locator("select").selectOption({ index: 29 });
    assert.equal(await page.locator("#difference strong").innerText(), initial);
    await audit.getByRole("button", { name: "English" }).press("Enter");
    const omitted = await audit.locator("select").inputValue();
    const report = await page.locator("#sweep").innerText();
    const beforeSwap = await after.innerText();
    await page.locator("#swap").click();
    assert.equal(await audit.locator("select").inputValue(), omitted);
    assert.equal(await page.locator("#sweep").innerText(), report);
    const reverse = beforeSwap.replace(/[+−](?=[<0-9])/g, sign => sign === "+" ? "−" : "+");
    assert.equal(await after.innerText(), reverse);
    await page.locator("#power").press("Home");
    assert.equal(await audit.locator("select").inputValue(), omitted);
    assert.doesNotMatch(await after.innerText(), /0\.219/);
    await page.evaluate(() => (document.documentElement.style.fontSize = "200%"));
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1));
    await page.locator("#a").fill("");
    assert.ok(await audit.isHidden());
    assert.equal(await audit.locator("option").count(), 0);
    assert.ok(await page.locator("#metric-b").isVisible());
  });
}
