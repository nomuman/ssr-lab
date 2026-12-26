const el = (id) => document.getElementById(id);
const { examples, anchors } = Samples;
const fields = [el("a"), el("b")];
const labels = ["買わない", "たぶん買わない", "迷う", "たぶん買いたい", "買いたい"];
const lookup = new Map(examples.flatMap((pair) => pair.answers.map(({ text, sims }) => [text, sims])));
const selected = () => fields.map((field) => field.value.trim());
const power = () => Number(el("power").value);
const format = (number) => number.toFixed(2);
const state = { edited: false, last: 0, level: 2, answers: [], results: [], worker: null, reference: null, pending: false };
let draft = null;
let waitTimer;
let copyTimer;

function node(tag, text, className) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  if (className) element.className = className;
  return element;
}
function pressLevel(level, scroll = false) {
  state.level = level;
  document
    .querySelectorAll(".levels button")
    .forEach((button, index) => button.setAttribute("aria-pressed", String(index === level)));
  document
    .querySelectorAll("#bars button")
    .forEach((button, index) =>
      button.setAttribute("aria-expanded", String(el("detail").open && index === level)),
    );
  el("level-name").textContent = "段階 " + (level + 1) + "　" + labels[level];
  const rows = Array.from({ length: 6 }, (_, j) => {
    const i = level * 6 + j;
    const row = node("tr");
    const th = node("th", anchors[i]);
    th.scope = "row";
    row.append(th);
    state.answers.forEach((sims, k) => {
      const cell = node("td", sims ? sims[i].toFixed(3) : "—", fields[k].id);
      if (sims && sims[i] === sims[state.results[k].closest]) {
        cell.classList.add("closest");
        cell.append(node("span", "（30文中の最高値）", "sr"));
      }
      row.append(cell);
    });
    return row;
  });
  document.querySelector("tbody").replaceChildren(...rows);
  document.querySelectorAll("tfoot td").forEach((cell, i) => {
    cell.textContent = state.results[i]?.averages[level].toFixed(3) ?? "—";
  });
  if (scroll) {
    el("detail").open = true;
    el("detail").querySelector("summary").focus({ preventScroll: true });
    el("detail").scrollIntoView({ block: "start" });
  }
}
function compareLevels() {
  const comparisons = el("comparisons");
  comparisons.replaceChildren();
  state.results.forEach((result, k) => {
    if (!result) return;
    const { closest, averages } = result;
    const similarities = state.answers[k];
    if (similarities.lastIndexOf(similarities[closest]) !== closest) return;
    const single = Math.floor(closest / 6);
    const best = Math.max(...averages);
    const mean = averages.indexOf(best);
    if (averages[single] === best || averages.lastIndexOf(best) !== mean) return;
    const answer = fields[k].id.toUpperCase();
    const row = node("div");
    row.append(node("strong", answer, fields[k].id));
    for (const [title, level] of [["最も近い1文", single], ["6文の平均が最大", mean]]) {
      const button = node("button", title + " → " + (level + 1));
      button.setAttribute("aria-label", "回答 " + answer + "、" + title + "、段階 " + (level + 1));
      button.onclick = () => pressLevel(level);
      row.append(button);
    }
    comparisons.append(row);
  });
}

function makeBar(level) {
  const button = node("button");
  const description = ["段階 " + (level + 1) + " " + labels[level]];
  button.setAttribute("aria-controls", "detail");
  const group = node("span", undefined, "group");
  state.results.forEach((result, index) => {
    if (!result) return;
    const percent = SSR.distribute(result.weights)[level].toFixed(1);
    const col = node("span", undefined, "col " + fields[index].id);
    col.style.setProperty("--percent", percent + "%");
    col.dataset.answer = fields[index].id.toUpperCase();
    col.append(node("span", percent, "value"));
    description.push(fields[index].id.toUpperCase() + " " + percent + "%");
    group.append(col);
  });
  const tick = node("span", level + 1, "tick");
  tick.dataset.label = labels[level];
  button.append(group, tick);
  button.setAttribute("aria-label", description.join("、") + "、基準文を見る");
  button.onclick = () => pressLevel(level, true);
  return button;
}
function resetCopy() {
  clearTimeout(copyTimer);
  el("fallback").hidden = true;
  el("fallback").querySelector("textarea").value = "";
  el("copy").lastChild.textContent = "数値をコピー";
  el("copy-status").textContent = "";
}

let englishProbe = false;
function showProbe(preserve = false) {
  const probe = el("flip");
  const select = el("probe-select");
  const previous = select.value;
  select.replaceChildren();
  const [left, right] = state.results;
  probe.hidden = !left || !right;
  if (probe.hidden) {
    select.onchange = null;
    el("sweep").textContent = "";
    el("witness").onclick = null;
    el("witness").hidden = true;
    for (const id of ["probe-context", "probe-count", "probe-gap", "probe-pair", "probe-sentence"]) el(id).textContent = "";
    return;
  }
  const en = englishProbe;
  const delta = (n) => {
    if (Math.abs(n) <= 1e-10) return "0.000";
    const sign = n > 0 ? "+" : "−";
    return sign + (Math.abs(n) < 0.001 ? "<0.001" : Math.abs(n).toFixed(3));
  };
  const sample = examples[flipExample].answers;
  const [a, b] = selected();
  const match = a === sample[0].text && b === sample[1].text;
  el("probe-context").hidden = !match;
  el("probe-context").textContent = !match ? "" : en
    ? "A would try it for free. B would pay ¥500 per month. Can their scores trade places without changing either answer?"
    : "A は「無料なら」、B は「毎月500円でも」。回答を変えずに、点数の順番は入れ替わるでしょうか。";
  const gap = right.mean - left.mean;
  const trials = SSR.omitOne(...state.answers, power());
  const flips = trials.filter((row) => row.flips).length;
  const byImpact = [...trials].sort((a, b) =>
    Number(b.flips) - Number(a.flips) || Math.abs(b.gap - gap) - Math.abs(a.gap - gap),
  );
  probe.querySelector(".inside").lang = en ? "en" : "ja";
  el("probe-language").textContent = en ? "日本語" : "English";
  el("probe-count").textContent = en
    ? `${flips} of 30 omissions reverse the order. T = ${power()}`
    : `30通りのうち${flips}通りで逆転　T = ${power()}`;
  el("probe-label").textContent = en ? "Leave one sentence out of both scores" : "両方の採点から抜く基準文";
  el("probe-note").textContent = en
    ? "Only the affected level uses five sentences instead of six. Reversals come first, then larger changes in the gap. Ties within 1e−10 do not count. The chart and copy still use all 30. This tests sensitivity, not purchase likelihood."
    : "この段階だけ残り5文で平均します。逆転した例を先に、差の動きが大きい順に表示。差の絶対値が1e−10以下の同点は逆転に含めません。グラフとコピーは全30文のままです。購入率を示すものではありません。";
  for (const { index, gap, flips } of byImpact) {
    const level = Math.floor(index / 6) + 1;
    const id = en ? `Level ${level} #${index % 6 + 1}` : `段階${level}・${index % 6 + 1}文目`;
    const tag = flips ? (en ? "Flip" : "逆転") : "";
    select.add(new Option(`${id}   ${delta(gap)}  ${tag}`, String(index)));
  }
  if (preserve) select.value = previous;
  select.onchange = () => {
    const row = trials[Number(select.value)];
    const sweep = SSR.sensitivity(...state.answers, row.index);
    const counts = { flip: 0, same: 0, tie: 0 };
    for (const { result } of sweep) counts[result]++;
    el("sweep").textContent = en
      ? `Same omission across T = 1–30 · ${counts.flip} reversals, ${counts.same} unchanged, ${counts.tie} ties before or after.`
      : `同じ一文を抜いて T を1〜30まで変えると、逆転${counts.flip}通り、順序維持${counts.same}通り、除外前か後に同点${counts.tie}通り。`;
    const current = sweep[power() - 1].result;
    const other = sweep.filter(({ result }) => result !== current)
      .sort((a, b) => Math.abs(a.t - power()) - Math.abs(b.t - power()))[0];
    const jump = el("witness");
    jump.hidden = !other;
    jump.onclick = null;
    if (other) {
      const labels = en ? { flip: "Reversal", same: "Same order", tie: "Tie" }
        : { flip: "逆転", same: "順序維持", tie: "同点" };
      jump.textContent = labels[other.result] + " → T = " + other.t;
      jump.onclick = () => {
        el("power").value = other.t;
        render(true);
      };
    }
    const sentence = el("probe-sentence");
    sentence.textContent = anchors[row.index];
    if (en && anchors[row.index] === "考えられません。使う場面が思いつきません。") {
      const gloss = node("p", "I can’t see myself using it. I can’t think of a situation where I would.");
      gloss.lang = "en";
      sentence.append(gloss);
    }
    el("probe-gap").textContent = "B − A　" + delta(gap) + " → " + delta(row.gap);
    el("probe-pair").textContent = (en ? "Without it" : "除外後") + `　A ${row.a.toFixed(3)}　B ${row.b.toFixed(3)}`;
  };
  select.onchange();
}
el("probe-language").onclick = () => {
  englishProbe = !englishProbe;
  showProbe(true);
};

function render(keepProbe = false) {
  resetCopy();
  el("exponent").value = power();
  el("reset").disabled = power() === 10;
  const hasData = state.answers.some(Boolean);
  el("visual").hidden = !hasData;
  el("copy").hidden = !hasData;
  el("placeholder").hidden = hasData;
  el("detail").hidden = !hasData;
  document.querySelector(".adjust").hidden = !hasData;
  const refusal = examples[priceExample].answers[1].text;
  el("price-note").hidden = !hasData || !selected().includes(refusal);
  state.results = state.answers.map((sims) => (sims ? SSR.score(sims, power()) : null));
  compareLevels();
  showProbe(keepProbe);
  const [left, right] = state.results;
  const spoken = [];
  fields.forEach((field, i) => {
    const result = state.results[i];
    const group = el("metric-" + field.id);
    group.hidden = !result;
    group.querySelector("strong").textContent = result ? format(result.mean) : "";
    if (result) spoken.push(field.id.toUpperCase() + " の平均 " + format(result.mean));
  });
  el("difference").hidden = !(left && right);
  const diff = right && left ? right.mean - left.mean : 0;
  const absolute = format(Math.abs(diff));
  const signed = (absolute === "0.00" ? "" : diff > 0 ? "+" : "−") + absolute;
  el("difference").querySelector("strong").textContent = signed;
  if (left && right) spoken.push("差 " + signed);
  el("spoken").textContent = spoken.join("、");
  el("bars").replaceChildren(...(hasData ? labels.map((_, i) => makeBar(i)) : []));
  pressLevel(state.level);
}

const hasOwnText = (text) => text && !lookup.has(text);

const answerLimit = 120;
const lengthOf = (field) => Array.from(field.value).length;
const overLimit = (field) => lengthOf(field) > answerLimit;

function showLength(field) {
  const count = lengthOf(field);
  const extra = count - answerLimit;
  const label = el("limit-" + field.id);
  label.textContent = extra > 0
    ? `あと${extra}文字減らしてください`
    : extra >= -20 ? `${count} / ${answerLimit}` : "";
  if (extra > 0) field.setAttribute("aria-invalid", "true");
  else field.removeAttribute("aria-invalid");
  return extra > 0;
}

function drawControls(message = "") {
  const texts = selected();
  const invalid = fields.map(showLength).some(Boolean);
  const custom = texts.some(hasOwnText);
  el("restore").hidden = !draft;
  const ready = !!state.reference;
  const active = state.pending;
  const saved = state.answers.some(Boolean);
  const empty = !texts.some(Boolean);
  el("controls").hidden = !custom || saved || invalid;
  el("network").hidden = ready || active;
  el("run").hidden = active;
  el("run").textContent = ready ? "この端末で計算" : "モデルを読み込んで計算";
  el("stop").hidden = !active;
  el("unload").hidden = !ready || active;
  el("notice").textContent = message;
  el("hint").textContent = custom || empty ? "各120文字まで。回答は端末内で計算します。" : "";
  el("clear").textContent = draft ? "入力も消す" : "両方消す";
  el("waiting").textContent = invalid
    ? "120文字以内にしてください。"
    : empty
      ? "回答は1つでも計算できます。"
      : active
        ? "計算中…"
        : "計算後に分布を表示します。";
  el("swap").hidden = empty;
  el("clear").hidden = !draft && fields.every((field) => !field.value);
}

function closeModel(message = "") {
  clearTimeout(waitTimer);
  state.worker?.terminate();
  state.worker = null;
  state.reference = null;
  state.pending = false;
  drawControls(message);
}
function changed(keepProbe = false) {
  if (state.pending) closeModel();
  const texts = selected();
  const index = examples.findIndex(({ answers }) => answers.every(({ text }, i) => text === texts[i]));
  el("preset").value = index < 0 ? "" : String(index);
  if (index >= 0) state.last = index;
  const missing = texts.some(hasOwnText) || fields.some(overLimit);
  state.answers = texts.map((text) => (missing ? null : (lookup.get(text) ?? null)));
  render(keepProbe);
  drawControls();
}
function choose(index, exponent = power()) {
  if (state.edited) {
    draft = {
      values: fields.map((field) => field.value),
      answers: state.answers,
      power: power(),
      preset: el("preset").value,
      level: state.level,
      open: el("detail").open,
    };
    state.edited = false;
  }
  el("power").value = exponent;
  const pair = examples[(index + examples.length) % examples.length];
  fields.forEach((field, i) => (field.value = pair.answers[i].text));
  changed();
}
function failure() {
  closeModel(
    "計算できませんでした。通信と空きメモリを確認してください。例文は使えます。",
  );
}
function calculate() {
  if (state.pending) return;
  if (!selected().some(Boolean) || fields.some(overLimit)) return;
  state.pending = true;
  const task = () => {
    drawControls("回答を計算しています…");
    state.worker.postMessage({ type: "embed", texts: selected().filter(Boolean) });
  };
  waitTimer = setTimeout(
    () => closeModel("時間切れです。通信環境を確認して再試行してください。"),
    240000,
  );
  try {
    if (state.reference) {
      task();
      return;
    }
    drawControls("約163 MBのファイルを取得しています…");
    const url = URL.createObjectURL(
      new Blob(["(" + similarityWorker.toString() + ")()"], { type: "text/javascript" }),
    );
    try {
      state.worker = new Worker(url);
    } finally {
      URL.revokeObjectURL(url);
    }
    const worker = state.worker;
    worker.onerror = () => {
      if (state.worker === worker) failure();
    };
    worker.onmessage = ({ data }) => {
      if (state.worker !== worker) return;
      const { stage, now, all } = data;
      try {
        if (stage === "files") el("notice").textContent = `ファイルを取得中（${now} / ${all}件）`;
        if (stage === "setup") el("notice").textContent = "モデルを準備しています…";
        if (stage === "anchors" && now % 5 === 0)
          el("notice").textContent = `基準文を計算中（${now} / ${all}文）`;
        if (stage === "ready") {
          state.reference = data.anchors;
          task();
        }
        if (stage === "result") {
          state.answers = SSR.forAnswers(state.reference, selected(), data.vectors);
          clearTimeout(waitTimer);
          state.pending = false;
          render();
          drawControls("計算できました。モデルはこのページで続けて使えます。");
        }
        if (stage === "failed") failure();
      } catch {
        failure();
      }
    };
    worker.postMessage({ type: "load", anchors });
  } catch {
    failure();
  }
}

async function copyNumbers() {
  const start = ["回答", "T", "平均", "1 (%)", "2 (%)", "3 (%)", "4 (%)", "5 (%)"];
  const lines = [start];
  state.results.forEach((result, i) => {
    if (result)
      lines.push([
        fields[i].id.toUpperCase(),
        power(),
        format(result.mean),
        ...SSR.distribute(result.weights),
      ]);
  });
  const text = lines.map((row) => row.join("\t")).join("\n");
  const results = state.results;
  try {
    await navigator.clipboard.writeText(text);
    if (results !== state.results) return;
    el("copy").lastChild.textContent = "コピーしました";
    el("copy-status").textContent = "数値をコピーしました";
    clearTimeout(copyTimer);
    copyTimer = setTimeout(resetCopy, 2400);
  } catch {
    if (results !== state.results) return;
    el("fallback").hidden = false;
    const output = el("fallback").querySelector("textarea");
    output.value = text;
    output.select();
  }
}
examples.forEach(({ title }, index) => el("preset").add(new Option(title, index)));
labels.forEach((label, i) => {
  const button = node("button", i + 1);
  button.setAttribute("aria-label", `段階 ${i + 1}　${label}`);
  button.onclick = () => pressLevel(i);
  document.querySelector(".levels").append(button);
});
function editAnswers() {
  state.edited = selected().some(Boolean);
  changed();
}

fields.forEach((field) => field.addEventListener("input", editAnswers));
el("preset").onchange = (event) => {
  if (event.target.value !== "") choose(Number(event.target.value));
  else if (draft) restore();
  else clearAnswers();
};
el("prev").onclick = () => choose(state.last - 1);
el("next").onclick = () => choose(state.last + 1);
el("swap").onclick = () => {
  const [a, b] = fields;
  [a.value, b.value] = [b.value, a.value];
  if (!state.pending && state.answers.some(Boolean) && selected().some(hasOwnText)) {
    state.answers.reverse();
    render(true);
    drawControls();
  } else changed(true);
};
function restore() {
  if (!draft) return;
  if (state.pending) closeModel();
  fields.forEach((field, i) => (field.value = draft.values[i]));
  el("power").value = draft.power;
  state.level = draft.level;
  el("detail").open = draft.open;
  state.answers = draft.answers;
  state.edited = true;
  el("preset").value = draft.preset;
  draft = null;
  render();
  drawControls();
  fields[0].focus();
}

function clearAnswers() {
  draft = null;
  fields.forEach((field) => (field.value = ""));
  editAnswers();
  fields[0].focus();
}

el("restore").onclick = restore;
el("clear").onclick = clearAnswers;
el("back-to-chart").onclick = () => {
  const bar = el("bars").children[state.level];
  bar.focus({ preventScroll: true });
  el("chart-title").scrollIntoView({ block: "start" });
};
el("copy").onclick = copyNumbers;
el("power").oninput = () => render(true);
el("reset").onclick = () => {
  el("power").value = 10;
  render(true);
};
el("detail").ontoggle = () => pressLevel(state.level);
el("run").onclick = calculate;
el("stop").onclick = () => closeModel("処理を中止しました。");
el("unload").onclick = () => closeModel("モデルを閉じました。");
const priceExample = examples.findIndex(({ title }) => title === "値上げへの反応");
el("try-failure").onclick = () => choose(priceExample, 10);
window.addEventListener("pagehide", () => {
  draft = null;
  closeModel();
});
const flipExample = examples.findIndex(({ title }) => title === "支払う条件");
choose(location.hash === "#flip" ? flipExample : location.hash === "#price" ? priceExample : 0);
if (location.hash === "#flip") el("flip").open = true;
el("worksheet").hidden = false;

function showMethod() {
  const notes = el("method").closest("details");
  notes.open = true;
  notes.scrollIntoView({ block: "start" });
}

document.querySelector('a[href="#method"]').addEventListener("click", showMethod);
window.addEventListener("hashchange", () => {
  if (location.hash === "#method") showMethod();
});
window.addEventListener("pageshow", (event) => {
  if (!event.persisted && location.hash === "#method") requestAnimationFrame(showMethod);
});
