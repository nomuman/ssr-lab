const { test } = require("node:test");
const assert = require("node:assert/strict");
const { score, similarities, distribute } = require("../docs/score.js");
const close = (a, b) => assert.ok(Math.abs(a - b) < 1e-8, String(a) + " != " + b);
const perLevel = (...values) => values.flatMap((v) => Array(6).fill(v));

test("use six anchors per level and raise their mean to T, with a floor of 0.01", () => {
  const s = perLevel(-0.2, 0, 0.02, 0.1, 0.3);
  s[24] = 0;
  s[29] = 0.6;
  const r = score(s, 2);
  [1, 1, 4, 100, 900].forEach((n, i) => close(r.weights[i], n / 1006));
  close(r.mean, (1 + 2 + 12 + 400 + 4500) / 1006);
  close(r.averages[4], 0.3);
  assert.equal(r.closest, 29);
});

test("calculate cosine similarity even when vectors are not unit length", () => {
  assert.deepEqual(
    similarities(
      [
        [1, 0],
        [0, -2],
        [0, 3],
      ],
      [0, 8],
    ),
    [0, -1, 1],
  );
  assert.throws(() => similarities([[0, 0]], [0, 1]));
  assert.throws(() => similarities([[1]], [1, 0]));
});

test("flat, empty and invalid series cannot imply confidence", () => {
  const uniform = score(perLevel(0.5, 0.5, 0.5, 0.5, 0.5), 10);
  close(uniform.mean, 3);
  assert.deepEqual(uniform.weights, [0.2, 0.2, 0.2, 0.2, 0.2]);
  assert.throws(() => score([], 10));
  assert.throws(() => score(Array(30).fill(NaN), 10));
  assert.throws(() => score(Array(30).fill(0), 0));
});
test("display percentages in tenths that sum to exactly 100%", () => {
  for (const w of [
    [1 / 3, 1 / 3, 1 / 3, 0, 0],
    [0.4531, 0.3502, 0.0844, 0.0547, 0.0576],
  ]) {
    const pct = distribute(w);
    close(
      pct.reduce((a, b) => a + b, 0),
      100,
    );
    pct.forEach((p, i) => assert.ok(Math.abs(p - w[i] * 100) < 0.100001));
  }
});

test("the six offline pairs use the lab anchors and cover a misleading refusal", () => {
  const { examples, anchors } = require("../docs/examples.js");
  assert.deepEqual(anchors, Object.values(require("../anchors_v2.json")).flat());
  assert.equal(examples.length, 6);
  const seen = new Set();
  for (const { answers } of examples) {
    assert.equal(answers.length, 2);
    for (const { text, sims } of answers) {
      assert.ok(text.trim() && !seen.has(text));
      seen.add(text);
      for (const exponent of [1, 10, 30]) {
        const result = score(sims, exponent);
        close(
          distribute(result.weights).reduce((a, b) => a + b, 0),
          100,
        );
      }
    }
  }
  const meanOf = (text) =>
    score(examples.flatMap((pair) => pair.answers).find((answer) => answer.text === text).sims).mean.toFixed(
      2,
    );
  assert.equal(meanOf("今の機能で十分なので、申し込みません。"), "1.82");
  assert.equal(meanOf("探していた機能です。今日申し込みます。"), "4.73");
  assert.equal(meanOf("月980円なら高いので、契約は見送ります。"), "4.23");
});

test("switch from a pair to one answer without assigning B to A", () => {
  const { forAnswers } = require("../docs/score.js");
  const anchors = [
      [1, 0],
      [0, 1],
    ],
    x = [1, 0],
    y = [0, 1];
  assert.deepEqual(forAnswers(anchors, ["A", "B"], [x, y]), [x, y]);
  assert.deepEqual(forAnswers(anchors, ["", "B"], [y]), [null, y]);
  assert.deepEqual(forAnswers(anchors, ["A", ""], [x]), [x, null]);
  assert.throws(() => forAnswers(anchors, ["A", "B"], [x]));
});
