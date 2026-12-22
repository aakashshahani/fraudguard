// FraudGuard site: everything comes from data/results.json, written by
// scripts/export_site_data.py from the frozen model and the committed reports.
import * as d3 from "https://cdn.jsdelivr.net/npm/d3@7.9.0/+esm";

const css = (n, el = document.documentElement) => getComputedStyle(el).getPropertyValue(n).trim();
// Every chart is drawn at the width it is shown at, so its text stays readable on a phone.
const redraw = [];
const chart = (draw) => { draw(); redraw.push(draw); };
const widthOf = (sel, max) => Math.max(280, Math.min(max, document.querySelector(sel).parentElement.clientWidth || max));
const fresh = (sel, w, h) => { const s = d3.select(sel); s.attr("viewBox", `0 0 ${w} ${h}`).selectAll("*").remove(); return s; };
const R = await fetch("data/results.json").then((r) => r.json());
const fill = (sel, text) => { for (const el of document.querySelectorAll(sel)) el.textContent = text; };
const pct = (x) => `${Math.round(x * 100)}%`;

// --------------------------------------------------------- the decision desk
const T = R.validation.table;
const N = T.n, P = T.positives;
fill("[data-val-n]", N.toLocaleString());
const state = { i: d3.minIndex(T.thresholds, (t) => Math.abs(t - R.threshold.threshold)), ratio: 10 };
const thr = document.getElementById("thr");
const ratio = document.getElementById("ratio");
thr.max = T.thresholds.length - 1;

const at = (i, k = state.ratio) => {
  const tp = T.tp[i], fp = T.fp[i], fn = P - tp;
  return { tp, fp, fn, cost: (k * fn + fp) / N, recall: tp / P, precision: tp + fp ? tp / (tp + fp) : 1 };
};
const cheapest = () => d3.minIndex(T.thresholds, (_, i) => at(i).cost);

function update() {
  const r = at(state.i);
  thr.value = state.i;
  ratio.value = state.ratio;
  document.getElementById("thr-out").textContent = T.thresholds[state.i].toFixed(3);
  document.getElementById("ratio-out").textContent = state.ratio;
  const per = (x) => Math.round((x / N) * 10000).toLocaleString();
  document.getElementById("caught").textContent = per(r.tp);
  document.getElementById("missed").textContent = per(r.fn);
  document.getElementById("blocked").textContent = per(r.fp);
  document.getElementById("recall").textContent = pct(r.recall);
  document.getElementById("precision").textContent = pct(r.precision);
  document.getElementById("cost").textContent = r.cost.toFixed(3);
  document.getElementById("rest").textContent = per(N - r.tp - r.fn - r.fp);
  thr.setAttribute("aria-valuetext", `${T.thresholds[state.i].toFixed(3)}: per 10,000 payments, ${per(r.tp)} frauds stopped, ${per(r.fn)} let through, ${per(r.fp)} good customers blocked`);
  drawField(r);
  drawCost();
}
thr.addEventListener("input", () => { state.i = Number(thr.value); update(); });
ratio.addEventListener("input", () => { state.ratio = Number(ratio.value); update(); });
document.getElementById("to-best").addEventListener("click", () => { state.i = cheapest(); update(); });
document.getElementById("to-chosen").addEventListener("click", () => {
  state.ratio = 10;
  state.i = d3.minIndex(T.thresholds, (t) => Math.abs(t - R.threshold.threshold));
  update();
});

// Ten thousand squares, one per payment: frauds first, then blocked customers, then the rest.
const desk = document.querySelector(".desk");
function drawField(r) {
  const cv = document.getElementById("field"), w = cv.parentElement.clientWidth;
  const cols = w < 560 ? 100 : 200, rows = 10_000 / cols, cell = w / cols, h = rows * cell;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); cv.style.height = `${h}px`;
  const g = cv.getContext("2d");
  g.scale(dpr, dpr);
  const share = (x) => Math.round((x / N) * 10_000), gap = Math.min(1, cell * 0.25);
  let k = 0;
  for (const [n, c] of [[share(r.tp), "--caught"], [share(r.fn), "--fraud"], [share(r.fp), "--legit"], [10_000, "--bar"]]) {
    g.fillStyle = css(c, desk);
    for (const end = Math.min(10_000, k + n); k < end; k++) {
      g.fillRect(Math.floor(k / rows) * cell, (k % rows) * cell, cell - gap, cell - gap);
    }
  }
}

const cost = d3.select("#costchart");
function drawCost() {
  // drawn at the width it's shown at, so the text stays readable on a phone
  const w = Math.max(320, Math.min(1100, document.querySelector(".cost-chart").clientWidth || 1000));
  const narrow = w < 600;
  const h = narrow ? 220 : 260, m = { t: 16, r: 16, b: 36, l: 44 };
  cost.attr("viewBox", `0 0 ${w} ${h}`).selectAll("*").remove();
  const x = d3.scaleLog([T.thresholds[0], T.thresholds.at(-1)], [m.l, w - m.r]);
  const costs = T.thresholds.map((_, i) => at(i).cost);
  const none = (state.ratio * P) / N;                       // block nothing: every fraud is missed
  const y = d3.scaleLinear([0, Math.max(d3.max(costs), none) * 1.05], [h - m.b, m.t]).nice();
  cost.append("g").attr("class", "grid").selectAll("line").data(y.ticks(4)).join("line")
    .attr("x1", m.l).attr("x2", w - m.r).attr("y1", y).attr("y2", y);
  cost.append("g").attr("class", "axis").attr("transform", `translate(0,${h - m.b})`)
    .call(d3.axisBottom(x).tickValues(narrow ? [0.002, 0.01, 0.05, 0.2, 0.99] : [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 0.99]).tickFormat(d3.format("~g")).tickSize(0).tickPadding(8))
    .call((g) => g.select(".domain").remove());
  cost.append("g").attr("class", "axis").attr("transform", `translate(${m.l},0)`)
    .call(d3.axisLeft(y).ticks(4).tickSize(0).tickPadding(8)).call((g) => g.select(".domain").remove());
  cost.append("line").attr("x1", m.l).attr("x2", w - m.r).attr("y1", y(none)).attr("y2", y(none))
    .attr("stroke", css("--ink-3", desk)).attr("stroke-dasharray", "4 4");
  cost.append("text").attr("x", w - m.r).attr("y", y(none) - 6).attr("text-anchor", "end").text("block nothing");
  cost.append("text").attr("x", (m.l + w - m.r) / 2).attr("y", h - 4).attr("text-anchor", "middle").text("threshold (log scale)");
  cost.append("path").attr("fill", "none").attr("stroke", css("--ink", desk)).attr("stroke-width", 2)
    .attr("d", d3.line().x((_, i) => x(T.thresholds[i])).y((c) => y(c))(costs));
  const b = cheapest();
  cost.append("circle").attr("cx", x(T.thresholds[b])).attr("cy", y(costs[b])).attr("r", 9)
    .attr("fill", "none").attr("stroke", css("--caught", desk)).attr("stroke-width", 2.5);
  cost.append("circle").attr("cx", x(T.thresholds[state.i])).attr("cy", y(costs[state.i])).attr("r", 6)
    .attr("fill", css("--fraud", desk)).attr("stroke", css("--panel", desk)).attr("stroke-width", 2);
}
update();
let resizeTimer;
const redrawAll = () => { update(); for (const draw of redraw) draw(); };
let lastWidth = window.innerWidth;
window.addEventListener("resize", () => {
  if (window.innerWidth === lastWidth) return;      // phones fire this when the address bar hides
  lastWidth = window.innerWidth;
  clearTimeout(resizeTimer); resizeTimer = setTimeout(redrawAll, 150);
});
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", redrawAll);

// --------------------------------------------------------------- results
{
  const t = R.test_recorded, v = R.validation.val_pr_auc, base = R.prevalence.test;
  fill("[data-test-prauc]", t.pr_auc.toFixed(3));
  fill("[data-val-prauc]", v.toFixed(3));
  fill("[data-lift]", Math.round(t.pr_auc / base));
  fill("[data-test-pr]", `${pct(t.precision)} and ${pct(t.recall)}`);
  chart(() => {
  const rows = [
    ["Guessing (the fraud rate)", base, css("--bar")],
    ["Validation month", v, css("--legit")],
    ["Test month, scored once", t.pr_auc, css("--fraud")],
  ];
  const w = widthOf("#prauc", 760), stack = w < 520, rowH = stack ? 56 : 46, m = { t: 6, r: 60, b: 28, l: stack ? 4 : 190 };
  const h = m.t + m.b + rows.length * rowH;
  const s = fresh("#prauc", w, h);
  const x = d3.scaleLinear([0, 0.7], [m.l, w - m.r]);
  s.append("g").attr("class", "grid").selectAll("line").data(x.ticks(7)).join("line")
    .attr("x1", x).attr("x2", x).attr("y1", m.t).attr("y2", h - m.b);
  s.append("g").attr("class", "axis").attr("transform", `translate(0,${h - m.b})`)
    .call(d3.axisBottom(x).ticks(7).tickSize(0).tickPadding(8)).call((g) => g.select(".domain").remove());
  rows.forEach(([name, val, c], i) => {
    const yc = m.t + i * rowH + rowH / 2;
    if (stack) s.append("text").attr("class", "name").attr("x", m.l).attr("y", yc - 14).text(name);
    else s.append("text").attr("class", "name").attr("x", m.l - 12).attr("y", yc + 4).attr("text-anchor", "end").text(name);
    s.append("rect").attr("x", m.l).attr("y", yc - (stack ? 8 : 12)).attr("width", x(val) - m.l).attr("height", 24).attr("rx", 4).attr("fill", c);
    s.append("text").attr("class", "val").attr("x", x(val) + 8).attr("y", yc + (stack ? 8 : 4)).text(val.toFixed(3));
  });
  });
}

// ------------------------------------------------------------------ time
chart(() => {
  const D = R.daily, days = D.day;
  const w = widthOf("#timeline", 820), narrow = w < 520, h = 330, m = { l: 40, r: 8 }, top = { t: 22, b: 150 }, bot = { t: 190, b: 300 };
  const s = fresh("#timeline", w, h);
  const x = d3.scaleLinear([d3.min(days), d3.max(days) + 1], [m.l, w - m.r]);
  for (const [split, c, label] of [["train", "--train", "training"], ["val", "--val", narrow ? "valid." : "validation"], ["test", "--test", "test"]]) {
    const [a, b] = R.split_days[split];
    s.append("rect").attr("x", x(a)).attr("width", x(b) - x(a)).attr("y", top.t).attr("height", bot.b - top.t).attr("fill", css(c));
    s.append("text").attr("x", (x(a) + x(b)) / 2).attr("y", 14).attr("text-anchor", "middle").attr("class", "name").text(label);
  }
  const yN = d3.scaleLinear([0, d3.max(D.n)], [top.b, top.t]).nice();
  const rate = D.fraud.map((f, i) => f / D.n[i]);
  const yR = d3.scaleLinear([0, d3.max(rate)], [bot.b, bot.t]).nice();
  s.append("g").attr("class", "axis").attr("transform", `translate(${m.l},0)`)
    .call(d3.axisLeft(yN).ticks(3).tickFormat(d3.format("~s")).tickSize(0).tickPadding(6)).call((g) => g.select(".domain").remove());
  s.append("g").attr("class", "axis").attr("transform", `translate(${m.l},0)`)
    .call(d3.axisLeft(yR).ticks(3).tickFormat(d3.format(".0%")).tickSize(0).tickPadding(6)).call((g) => g.select(".domain").remove());
  s.append("text").attr("x", m.l + 4).attr("y", top.t + 12).attr("class", "name").text("payments per day");
  s.append("text").attr("x", m.l + 4).attr("y", bot.t + 12).attr("class", "name").text("share that were fraud");
  s.append("path").attr("fill", css("--ink-2")).attr("opacity", 0.55)
    .attr("d", d3.area().x((_, i) => x(days[i])).y0(yN(0)).y1((n) => yN(n)).curve(d3.curveStepAfter)(D.n));
  s.append("path").attr("fill", "none").attr("stroke", css("--fraud")).attr("stroke-width", 1.6)
    .attr("d", d3.line().x((_, i) => x(days[i])).y((r) => yR(r))(rate));
  s.append("g").attr("class", "axis").attr("transform", `translate(0,${bot.b})`)
    .call(d3.axisBottom(x).ticks(narrow ? 4 : 8).tickFormat((d) => `day ${d}`).tickSize(0).tickPadding(8)).call((g) => g.select(".domain").remove());
  const tip = d3.select("#ttip"), host = document.querySelector("#time .chart");
  s.append("rect").attr("x", m.l).attr("y", top.t).attr("width", w - m.l - m.r).attr("height", bot.b - top.t).attr("fill", "transparent")
    .on("mousemove", (e) => {
      const i = Math.max(0, Math.min(days.length - 1, d3.bisectLeft(days, Math.floor(x.invert(d3.pointer(e)[0])))));
      const [px, py] = d3.pointer(e, host);
      tip.html(`<b>Day ${days[i]}</b><br>${D.n[i].toLocaleString()} payments<br>${(rate[i] * 100).toFixed(1)}% fraud`)
        .style("left", `${Math.min(px + 14, host.clientWidth - 150)}px`).style("top", `${py}px`).style("opacity", 1);
    })
    .on("mouseleave", () => tip.style("opacity", 0));
});

// ------------------------------------------------------------- the model
fill("[data-history]", `${(R.shap_history_share * 100).toFixed(1)}%`);
const HISTORY = new Set(["uid_prior_count", "card1_prior_count", "uid_amt_expanding_mean",
  "uid_amt_expanding_std", "v_missing_count", "has_identity"]);
function hbars(sel, rows, value, color, fmt, domain, refLine) {
  chart(() => {
  const w = widthOf(sel, 620), rowH = 26;
  const m = { t: 6, r: 52, b: 26, l: 8 + 7 * d3.max(rows, (r) => r.feature.length) };   // room for the longest name
  const h = m.t + m.b + rows.length * rowH;
  const s = fresh(sel, w, h);
  const x = d3.scaleLinear(domain, [m.l, w - m.r]);
  s.append("g").attr("class", "axis").attr("transform", `translate(0,${h - m.b})`)
    .call(d3.axisBottom(x).ticks(4).tickFormat(fmt).tickSize(0).tickPadding(6)).call((g) => g.select(".domain").remove());
  if (refLine !== undefined) {
    s.append("line").attr("x1", x(refLine)).attr("x2", x(refLine)).attr("y1", m.t).attr("y2", h - m.b)
      .attr("stroke", css("--fraud")).attr("stroke-dasharray", "3 3");
  }
  rows.forEach((r, i) => {
    const yc = m.t + i * rowH + rowH / 2;
    s.append("text").attr("class", "name").attr("x", m.l - 8).attr("y", yc + 4).attr("text-anchor", "end").text(r.feature);
    s.append("rect").attr("x", x(domain[0])).attr("y", yc - 8).attr("height", 16).attr("rx", 3)
      .attr("width", x(value(r)) - x(domain[0])).attr("fill", color(r));
    s.append("text").attr("class", "val").attr("x", x(value(r)) + 6).attr("y", yc + 4).text(fmt(value(r)));
  });
  });
}
hbars("#shap", R.shap_top, (r) => r.share, (r) => (HISTORY.has(r.feature) ? css("--legit") : css("--bar")),
  d3.format(".1%"), [0, d3.max(R.shap_top, (r) => r.share) * 1.1]);
hbars("#adv", R.adversarial.features, (r) => r.adversarial_auc, (r) => (r.flagged ? css("--fraud") : css("--bar")),
  d3.format(".2f"), [0.5, 0.8], R.adversarial.threshold);

// ----------------------------------------------------------------- serving
{
  // "before" = the same benchmark on the pandas assembler + pickled pipeline (commit 27a5cd9's parent)
  const L = R.latency, before = { p50: 63.94, p99: 144.41 };
  fill("[data-p50]", `${L.e2e_p50_ms.toFixed(1)} ms`);
  const rows = () => [["Before, median", before.p50, css("--bar")], ["Before, 99th pct.", before.p99, css("--bar")],
    ["Now, median", L.e2e_p50_ms, css("--caught")], ["Now, 99th pct.", L.e2e_p99_ms, css("--caught")]];
  chart(() => {
  const w = widthOf("#latency", 760), rowH = 40, m = { t: 6, r: 70, b: 28, l: w < 420 ? 122 : 150 };
  const h = m.t + m.b + rows().length * rowH;
  const s = fresh("#latency", w, h);
  const x = d3.scaleLinear([0, 150], [m.l, w - m.r]);
  s.append("g").attr("class", "axis").attr("transform", `translate(0,${h - m.b})`)
    .call(d3.axisBottom(x).ticks(w < 420 ? 3 : 5).tickFormat((d) => `${d} ms`).tickSize(0).tickPadding(6)).call((g) => g.select(".domain").remove());
  rows().forEach(([name, v, c], i) => {
    const yc = m.t + i * rowH + rowH / 2;
    s.append("text").attr("class", "name").attr("x", m.l - 10).attr("y", yc + 4).attr("text-anchor", "end").text(name);
    s.append("rect").attr("x", m.l).attr("y", yc - 11).attr("height", 22).attr("rx", 4).attr("width", Math.max(2, x(v) - m.l)).attr("fill", c);
    s.append("text").attr("class", "val").attr("x", x(v) + 8).attr("y", yc + 4).text(`${v.toFixed(1)} ms`);
  });
  });
}
