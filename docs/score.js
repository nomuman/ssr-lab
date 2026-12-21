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
    const raised = averages.map((n) => Math.max(n, 0.01) ** exponent);
    const total = raised.reduce((a, b) => a + b, 0);
    const weights = raised.map((n) => n / total);
    const mean = weights.reduce((sum, value, i) => sum + (i + 1) * value, 0);
    const closest = similarities.indexOf(Math.max(...similarities));
    return { weights, mean, averages, closest };
  }

  function distribute(weights) {
    const order = weights.map((weight, i) => ({ i, remainder: (weight * 1000) % 1 }));
    const tenths = weights.map((w) => Math.floor(w * 1000));
    const missing = 1000 - tenths.reduce((a, b) => a + b, 0);
    order.sort((a, b) => b.remainder - a.remainder);
    for (const { i } of order.slice(0, missing)) tenths[i]++;
    return tenths.map((n) => n / 10);
  }
  return { score, similarities, forAnswers, distribute };
})();

if (typeof module !== "undefined") module.exports = SSR;
