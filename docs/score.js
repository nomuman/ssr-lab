const SSR = (() => {
  function unit(vector) {
    const size = Math.hypot(...vector);
    if (!Number.isFinite(size) || !size) throw Error("Missing embedding");
    return Array.from(vector, (x) => x / size);
  }

  function similarities(anchors, vector) {
    const normalized = unit(vector);
    return anchors.map((anchor) => {
      if (anchor.length !== vector.length) throw Error("Embedding dimensions differ");
      const dot = unit(anchor).reduce((n, v, i) => n + v * normalized[i], 0);
      return Math.max(-1, Math.min(1, dot));
    });
  }

  function forAnswers(anchors, texts, vectors) {
    if (vectors.length !== texts.filter(Boolean).length) throw Error("Unexpected response count");
    let next = 0;
    return texts.map((text) => (text ? similarities(anchors, vectors[next++]) : null));
  }

  function score(similarities, exponent = 10) {
    if (similarities.length !== 30 || !similarities.every((n) => Number.isFinite(n) && Math.abs(n) <= 1))
      throw Error("Expected 30 cosine similarities");
    if (!Number.isInteger(exponent) || exponent < 1 || exponent > 30) throw Error("Invalid exponent");
    const averages = Array.from(
      { length: 5 },
      (_, i) => similarities.slice(i * 6, i * 6 + 6).reduce((a, b) => a + b, 0) / 6,
    );
    const closest = similarities.indexOf(Math.max(...similarities));
    return { ...aggregate(averages, exponent), averages, closest };
  }

  function aggregate(averages, exponent) {
    const raised = averages.map((n) => Math.max(n, 0.01) ** exponent);
    const total = raised.reduce((a, b) => a + b, 0);
    const weights = raised.map((n) => n / total);
    const mean = weights.reduce((sum, value, i) => sum + (i + 1) * value, 0);
    return { weights, mean };
  }

  function omitOne(left, right, exponent = 10) {
    const originalA = score(left, exponent);
    const originalB = score(right, exponent);
    const originalGap = originalB.mean - originalA.mean;
    function trial(sims, result, index) {
      const level = Math.floor(index / 6);
      const start = level * 6;
      const retained = sims.slice(start, start + 6).filter((_, j) => start + j !== index);
      const averages = result.averages.slice();
      averages[level] = retained.reduce((sum, v) => sum + v, 0) / retained.length;
      return aggregate(averages, exponent).mean;
    }
    return Array.from({ length: 30 }, (_, index) => {
      const a = trial(left, originalA, index);
      const b = trial(right, originalB, index);
      const gap = b - a;
      const flips = Math.abs(originalGap) > 1e-10 && Math.abs(gap) > 1e-10 && originalGap * gap < 0;
      return { index, a, b, gap, flips };
    });
  }

  // A sweep over the slider's actual settings. Count ties separately.
  function sensitivity(left, right, index) {
    if (!Number.isInteger(index) || index < 0 || index >= 30) throw Error("Invalid sentence");
    return Array.from({ length: 30 }, (_, offset) => {
      const t = offset + 1;
      const gap = score(right, t).mean - score(left, t).mean;
      const trial = omitOne(left, right, t)[index];
      const tied = Math.abs(gap) <= 1e-10 || Math.abs(trial.gap) <= 1e-10;
      return { t, result: tied ? "tie" : trial.flips ? "flip" : "same" };
    });
  }

  function distribute(weights) {
    const order = weights.map((weight, i) => ({ i, remainder: (weight * 1000) % 1 }));
    const tenths = weights.map((w) => Math.floor(w * 1000));
    const missing = 1000 - tenths.reduce((a, b) => a + b, 0);
    order.sort((a, b) => b.remainder - a.remainder);
    for (const { i } of order.slice(0, missing)) tenths[i]++;
    return tenths.map((n) => n / 10);
  }
  return { score, omitOne, sensitivity, similarities, forAnswers, distribute };
})();

if (typeof module !== "undefined") module.exports = SSR;
