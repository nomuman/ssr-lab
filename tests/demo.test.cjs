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

test("remove the same sentence from both answers, retaining equal level weights before raising", () => {
  const { omitOne } = require("../docs/score.js");
  const { examples } = require("../docs/examples.js");
  const [a, b] = examples[1].answers.map(({ sims }) => sims);
  const original = JSON.stringify([a, b]);
  for (const exponent of [1, 10, 30]) {
    const rows = omitOne(a, b, exponent);
    const swapped = omitOne(b, a, exponent);
    assert.equal(rows.length, 30);
    for (const [index, row] of rows.entries()) {
      const reference = (sims) => {
        const weights = Array.from({ length: 5 }, (_, level) => {
          const bucket = sims.filter((_, j) => Math.floor(j / 6) === level && j !== index);
          return Math.max(0.01, bucket.reduce((sum, x) => sum + x, 0) / bucket.length) ** exponent;
        });
        return weights.reduce((sum, x, j) => sum + x * (j + 1), 0) / weights.reduce((x, y) => x + y);
      };
      close(row.a, reference(a));
      close(row.b, reference(b));
      close(row.gap, -swapped[index].gap);
      assert.equal(row.flips, swapped[index].flips);
    }
  }
  assert.equal(JSON.stringify([a, b]), original);
  assert.ok(omitOne(a, b, 10).some((r) => r.flips));
  assert.ok(omitOne(a, a, 10).every((r) => r.gap === 0 && !r.flips));
  assert.throws(() => omitOne(a, [], 10));
  assert.throws(() => omitOne(a, b, -1));
});

test("a fixed omission is checked at every integer exponent and ties never flip", () => {
  const { sensitivity } = require("../docs/score.js");
  const a = perLevel(.4, .2, .3, .2, .4);
  const b = a.slice();
  b[0] = .3;
  assert.ok(sensitivity(a, b, 0).every(s => s.result === "tie"));
  assert.ok(sensitivity(a, a, 20).every(s => s.result === "tie"));
  b[24] = .8;
  const rows = sensitivity(a, b, 0);
  assert.deepEqual(rows.map(s => s.t), Array.from({ length: 30 }, (_, i) => i + 1));
  assert.ok(rows.every(s => s.result === "same"));
  assert.deepEqual(rows, sensitivity(b, a, 0));
  assert.throws(() => sensitivity(a, b, 30));
});
