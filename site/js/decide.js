/* The last room: one patient, 8 models, and the real steps each model takes to reach its risk. */
"use strict";
const UP = "#004d55", DOWN = "#8ac0c3", BASE_NAMES = { rf: "Random forest", knn: "Nearest neighbours", svc: "Support vector machine", nb: "Naive Bayes", dt: "Decision tree" };
const signed = (v, d = 1) => { const a = Math.abs(v).toFixed(d); return (+a === 0 ? "" : v > 0 ? "+" : "\u2212") + a; };
const between = (a, b, p) => a + (b - a) * p;

/* ------------------------------------------------------------------ one drawing per kind of model
   Each returns { el, steps: [text], at(p) }: at(0..1) draws the decision at that moment.        */
const Trace = {};

Trace.tree = (t, W, ctx) => {
  const kids = {}, by = {}; let leaves = 0, deep = 0;
  t.nodes.forEach(n => { by[n.id] = n; deep = Math.max(deep, n.depth); if (n.parent != null) (kids[n.parent] = kids[n.parent] || {})[n.side] = n; });
  const place = n => { const k = kids[n.id]; if (!k) { n.x = leaves++; return; } place(k.yes); place(k.no); n.x = (k.yes.x + k.no.x) / 2; };
  place(by[0]);
  const lane = Math.min(74, Math.max(40, 340 / (deep + 1))), H = deep * lane + 62, X = n => 22 + (leaves > 1 ? n.x / (leaves - 1) : .5) * (W - 44), Y = n => 24 + n.depth * lane;
  const path = [by[0], ...t.path.map(p => t.nodes.find(n => n.parent === p.node && n.side === (p.yes ? "yes" : "no")))], R = Math.min(12, Math.max(5, (W - 44) / leaves * .42));
  const pic = svg(W, H, "Decision tree with the path of this patient");
  t.nodes.forEach(n => { if (n.parent != null) pic.append(s("line", { x1: X(by[n.parent]), y1: Y(by[n.parent]), x2: X(n), y2: Y(n), stroke: RULE, "stroke-width": 2 })); });
  const walk = path.slice(1).map((n, i) => { const l = s("line", { x1: X(path[i]), y1: Y(path[i]), x2: X(path[i]), y2: Y(path[i]), stroke: INK, "stroke-width": 5, "stroke-linecap": "round" }); pic.append(l); return l; });
  t.nodes.forEach(n => pic.append(s("circle", { cx: X(n), cy: Y(n), r: n.on_path ? Math.max(R, 10) : R, fill: riskCss(n.risk), stroke: n.on_path ? INK : "#7d979d", "stroke-width": n.on_path ? 2.5 : 1,
    ...hover(`${n.leaf ? "Answer" : ctx.ask(n.column, n.threshold)[0]}\n${plural(n.patients, "training patient")}, ${pct(n.risk)} ${ctx.info.sick}`) })));
  path.slice(0, -1).forEach((n, i) => pic.append(s("text", { x: X(n) + (i && X(n) < X(path[i - 1]) ? -18 : 18), y: Y(n) - 8, "text-anchor": "middle", class: "b", text: i + 1 })));
  const you = s("circle", { r: 8, fill: PATIENT, stroke: INK, "stroke-width": 2.5, "pointer-events": "none" }); pic.append(you);
  return {
    el: pic, ms: 700 + 1100 * t.path.length,
    steps: t.path.map(p => { const [q, a] = ctx.ask(p.column, p.threshold, p.yes); return `${q}? ${a ? "Yes" : "No"}, ${ctx.has(p.column, p.value)}. Among ${plural(p.patients, "similar patient")}, ${pct(p.risk)} had ${ctx.info.sick}.`; }),
    at: p => {
      const n = t.path.length, q = Math.min(n, p * n), i = Math.min(n - 1, Math.floor(q)), f = n ? ease(part(q - i, .25, 1)) : 0;
      walk.forEach((l, k) => { const g = k < i ? 1 : k === i ? f : 0; l.setAttribute("x2", between(X(path[k]), X(path[k + 1]), g)); l.setAttribute("y2", between(Y(path[k]), Y(path[k + 1]), g)); l.style.opacity = g ? 1 : 0; });
      you.setAttribute("cx", n ? between(X(path[i]), X(path[i + 1]), f) : X(path[0])); you.setAttribute("cy", n ? between(Y(path[i]), Y(path[i + 1]), f) : Y(path[0]));
      return { risk: !n || p === 0 ? t.start : f > .9 ? path[i + 1].risk : path[i].risk, step: p === 1 ? n : i + (f > 0 ? 1 : 0) };
    },
  };
};

/* A line of risk with a moving head and a crosshair; used by the forests and the boosting models. */
function riskLine(W, H, values, ctx, label, tipText) {
  const L = 44, R = W - 12, B = H - 24, n = values.length, x = i => L + (n > 1 ? i / (n - 1) : 0) * (R - L), y = v => B - v * (B - 10), pic = svg(W, H, label);
  [0, .25, .5, .75, 1].forEach(v => pic.append(s("line", { x1: L, x2: R, y1: y(v), y2: y(v), stroke: GRID }), s("text", { x: L - 8, y: y(v) + 4, "text-anchor": "end", class: "ax", text: pct(v) })));
  const limit = s("line", { x1: L, x2: R, stroke: "#c22f30", "stroke-width": 1.5, "stroke-dasharray": "5 4" }), line = s("path", { fill: "none", stroke: ACCENT, "stroke-width": 2.5, "stroke-linejoin": "round" });
  const head = s("circle", { r: 8, fill: PATIENT, stroke: INK, "stroke-width": 2.5 }), cross = s("line", { y1: 8, y2: B, stroke: INK2, opacity: 0 });
  const hit = s("rect", { x: L, y: 0, width: R - L, height: B, fill: "transparent", onpointermove: e => { const r = pic.getBoundingClientRect(), i = Math.max(0, Math.min(n - 1, Math.round(((e.clientX - r.left) * W / r.width - L) / (R - L) * (n - 1)))); cross.setAttribute("x1", x(i)); cross.setAttribute("x2", x(i)); cross.setAttribute("opacity", 1); tipAt(e, tipText(i)); }, onpointerleave: () => { cross.setAttribute("opacity", 0); tipOff(); } });
  pic.append(limit, cross, line, head, hit);
  const setLimit = v => { limit.setAttribute("y1", y(v)); limit.setAttribute("y2", y(v)); }; setLimit(ctx.limit());
  return { pic, x, L, R, setLimit, to: q => { const i = Math.floor(q), f = q - i, v = i + 1 < n ? between(values[i], values[i + 1], f) : values[n - 1]; line.setAttribute("d", values.slice(0, i + 1).map((u, k) => `${k ? "L" : "M"}${x(k)} ${y(u)}`).join("") + `L${x(q)} ${y(v)}`); head.setAttribute("cx", x(q)); head.setAttribute("cy", y(v)); return v; } };
}

Trace.forest = (t, W, ctx) => {
  const n = t.votes.length; let sum = 0; const mean = t.votes.map((v, i) => (sum += v) / (i + 1));
  const size = Math.max(10, Math.min(24, Math.floor(Math.sqrt(W * 130 / n)) - 2)), detail = h("p", { class: "quiet", text: "Click one of the first squares to read that tree." });
  const cells = t.votes.map((v, i) => h("button", { type: "button", "aria-label": `Tree ${i + 1}: ${pct(v)}`, "aria-pressed": "false", tabindex: t.trees[i] ? 0 : -1, ...hover(`Tree ${i + 1} says ${pct(v)}`), onclick: e => {
    cells.forEach(c => c.setAttribute("aria-pressed", String(c === e.currentTarget)));
    detail.textContent = t.trees[i] ? `Tree ${i + 1}: ${t.trees[i].map(([c, thr, yes]) => { const [q, a] = ctx.ask(c, thr, yes); return `${q}? ${a ? "yes" : "no"}`; }).join(", then ") || "no question"}. It says ${pct(v)}.` : `Tree ${i + 1} says ${pct(v)}. Only the questions of the first ${t.trees.length} trees are kept.`;
  } }));
  const plot = riskLine(W, 180, mean, ctx, "Average of the trees", i => `After ${plural(i + 1, "tree")}: ${pct(mean[i], 1)}`), high = t.votes.filter(v => v >= .5).length;
  return {
    el: h("div", { class: "stack", style: "gap:.8rem" }, h("div", { class: "votes", style: `--s:${size}px` }, cells), detail, h("h3", { text: "Average of the trees so far" }), plot.pic), ms: 5200, setLimit: plot.setLimit,
    steps: [`Each of the ${n} trees asks its own questions, because each one learned from a different sample of the patients.`, `${high} trees say 50% or more, ${n - high} say less.`, `The answer is the average of all trees: ${pct(t.end, 1)}. One wrong tree changes almost nothing.`],
    at: p => { const q = ease(p) * .35 * (n - 1) + p * .65 * (n - 1), k = p === 0 ? 0 : Math.floor(q) + 1; cells.forEach((c, i) => { c.style.background = i < k ? riskCss(t.votes[i]) : ""; }); return { risk: plot.to(q), step: p === 1 ? 3 : p > .5 ? 2 : 1 }; },
  };
};

Trace.boosting = (t, W, ctx) => {
  const v = t.series, n = v.length, d = v.slice(1).map((a, i) => a - v[i]), max = Math.max(...d.map(Math.abs), 1e-6), ada = t.model === "AdaBoost";
  const plot = riskLine(W, 230, v, ctx, "Risk after each tree", i => i ? `After tree ${i}: ${pct(v[i], 1)}\nThis tree moved it by ${signed(100 * d[i - 1], 2)} points` : `Start: ${pct(v[0], 1)}`);
  const H = 92, mid = 46, bars = svg(W, H, "Correction made by each tree"), w = Math.max(1, Math.min(12, (plot.R - plot.L) / n - 1.5));
  bars.append(s("line", { x1: plot.L, x2: plot.R, y1: mid, y2: mid, stroke: INK2 }), s("text", { x: plot.L - 8, y: 14, "text-anchor": "end", class: "ax", text: signed(100 * max, max < .02 ? 1 : 0) }), s("text", { x: plot.L - 8, y: H - 4, "text-anchor": "end", class: "ax", text: signed(-100 * max, max < .02 ? 1 : 0) }));
  const sticks = d.map((a, i) => { const k = Math.abs(a) / max * 40, r = s("rect", { x: plot.x(i + 1) - w / 2, y: a >= 0 ? mid - k : mid, width: w, height: Math.max(.6, k), fill: a >= 0 ? UP : DOWN, opacity: 0, ...hover(`Tree ${i + 1}: ${signed(100 * a, 2)} points`) }); bars.append(r); return r; });
  const big = d.reduce((b, a, i) => Math.abs(a) > Math.abs(d[b]) ? i : b, 0);
  return {
    el: h("div", { class: "stack", style: "gap:.7rem" }, plot.pic, h("h3", { text: ada ? "How far each tree moved the risk, in points" : "Correction made by each tree, in points" }), bars), ms: 5200, setLimit: plot.setLimit,
    steps: [ada ? "It starts at 50%: no opinion yet." : `It starts at ${pct(v[0])}, the share of ${ctx.info.sick} in the training group.`, ada ? `Small trees are added one by one. The ones that were right more often in training count more.` : `Each new small tree corrects what the previous ones got wrong. Tree ${big + 1} moved this patient the most (${signed(100 * d[big])} points).`, `After ${n - 1} trees, the risk is ${pct(t.end, 1)}.`],
    at: p => { const q = p * (n - 1); sticks.forEach((r, i) => r.setAttribute("opacity", i < q ? 1 : 0)); return { risk: plot.to(q), step: p === 1 ? 3 : p > .08 ? 2 : 1 }; },
  };
};

Trace.linear = (t, W, ctx) => {
  const groups = {}; t.terms.forEach(k => { const { f } = ctx.col[k.column]; (groups[f.name] = groups[f.name] || { f, push: 0 }).push += k.push; });
  const all = Object.values(groups).sort((a, b) => Math.abs(b.push) - Math.abs(a.push)), rows = all.slice(0, 8), rest = all.slice(8);
  if (rest.length) rows.push({ rest: rest.length, push: rest.reduce((a, b) => a + b.push, 0) });
  let c = t.intercept; rows.forEach(r => { r.from = c; c += r.push; r.to = c; });
  const ends = [t.intercept, ...rows.map(r => r.to)], lo = Math.min(-3, ...ends) - .4, hi = Math.max(3, ...ends) + .4, L = Math.min(200, W * .38), R = W - 14, x = v => L + (v - lo) / (hi - lo) * (R - L), lane = 25, top = rows.length * lane + 6, H = top + 190, B = H - 26, y = v => B - v * 146, sig = v => 1 / (1 + Math.exp(-v));
  const pic = svg(W, H, "Pushes of each measurement, then the S-curve"); pic.append(s("line", { x1: x(0), x2: x(0), y1: 0, y2: B, stroke: RULE }));
  const bars = rows.map((r, i) => {
    const b = s("rect", { y: i * lane + 5, height: 15, rx: 3, fill: r.push >= 0 ? UP : DOWN }), name = r.rest ? `${r.rest} other measurements` : r.f.label;
    pic.append(s("g", hover(`${name}${r.rest ? "" : ": " + ctx.show(r.f)}\npushes the score by ${signed(r.push, 2)}`), s("rect", { x: 0, y: i * lane, width: W, height: lane, fill: "transparent" }), s("text", { x: L - 10, y: i * lane + 17, "text-anchor": "end", text: clip(name, L - 10) }), b)); return b;
  });
  [0, .5, 1].forEach(v => pic.append(s("line", { x1: L, x2: R, y1: y(v), y2: y(v), stroke: GRID }), s("text", { x: L - 10, y: y(v) + 4, "text-anchor": "end", class: "ax", text: pct(v) })));
  for (let v = Math.ceil(lo / 2) * 2; v <= hi; v += 2) pic.append(s("text", { x: x(v), y: H - 6, "text-anchor": "middle", class: "ax", text: v }));
  pic.append(s("path", { d: Array.from({ length: 80 }, (_, i) => { const v = between(lo, hi, i / 79); return `${i ? "L" : "M"}${x(v)} ${y(sig(v))}`; }).join(""), fill: "none", stroke: ACCENT, "stroke-width": 2.5 }));
  const drop = s("line", { stroke: INK, "stroke-width": 2, "stroke-dasharray": "3 4" }), across = s("line", { stroke: INK, "stroke-width": 2, "stroke-dasharray": "3 4" }), you = s("circle", { r: 8, fill: PATIENT, stroke: INK, "stroke-width": 2.5 }); pic.append(drop, across, you);
  const best = rows.find(r => !r.rest);
  return {
    el: pic, ms: 5600,
    steps: [`Every measurement pushes the score up (dark) or down (light). Here "${best.f.label}" pushes the most: ${signed(best.push, 2)}.`, `All pushes together give a score of ${signed(t.total, 2)}.`, `The S-curve turns this score into a risk between 0 and 100%: ${pct(t.end, 1)}.`],
    at: p => {
      const q = part(p, 0, .68) * rows.length; let now = t.intercept;
      rows.forEach((r, i) => { const f = ease(part(q, i, i + 1)), to = between(r.from, r.to, f); if (f > 0) now = to; bars[i].setAttribute("x", Math.min(x(r.from), x(to))); bars[i].setAttribute("width", Math.abs(x(to) - x(r.from))); });
      const fall = ease(part(p, .7, .86)), side = ease(part(p, .87, 1)), ty = y(sig(now)), start = Math.min(rows.length, Math.max(1, Math.ceil(q))) * lane - lane / 2 + 1;
      you.setAttribute("cx", x(now)); you.setAttribute("cy", between(start, ty, fall));
      drop.setAttribute("x1", x(now)); drop.setAttribute("x2", x(now)); drop.setAttribute("y1", start); drop.setAttribute("y2", between(start, ty, fall));
      across.setAttribute("x1", x(now)); across.setAttribute("x2", between(x(now), L, side)); across.setAttribute("y1", ty); across.setAttribute("y2", ty); across.style.opacity = side ? 1 : 0;
      return { risk: sig(now), step: p < .68 ? 1 : p < .86 ? 2 : 3 };
    },
  };
};

Trace.stacking = (t, W, ctx) => {
  const n = t.opinions.length, lane = 58, H = n * lane + 6, L = Math.min(190, W * .36), bw = Math.max(60, W * .24), fx = W - 62, fy = H / 2, max = Math.max(...t.opinions.map(o => Math.abs(o.weight))), pic = svg(W, H, "Five opinions combined by a sixth model");
  const parts = t.opinions.map((o, i) => {
    const y = i * lane + lane / 2, x0 = L + bw + 56, d = `M${x0} ${y}C${between(x0, fx, .5)} ${y} ${between(x0, fx, .5)} ${fy} ${fx - 40} ${fy}`, bar = s("rect", { x: L, y: y - 9, height: 18, width: 0, rx: 4, fill: riskCss(o.risk), stroke: "#7d979d" }), val = s("text", { x: L + bw + 8, y: y + 5, class: "b", text: pct(o.risk) });
    const line = s("path", { d, fill: "none", stroke: o.weight >= 0 ? ACCENT : "#b98a7a", "stroke-width": 1.5 + 9 * Math.abs(o.weight) / max, "stroke-linecap": "round", pathLength: 1, "stroke-dasharray": 1, "stroke-dashoffset": 1, opacity: .75 });
    pic.append(s("g", hover(`${BASE_NAMES[o.model]} says ${pct(o.risk, 1)}\nIts weight is ${o.weight.toFixed(2)}`), s("rect", { x: 0, y: y - lane / 2, width: W * .7, height: lane, fill: "transparent" }), s("text", { x: L - 10, y: y + 5, "text-anchor": "end", text: clip(BASE_NAMES[o.model], L - 10) }), s("rect", { x: L, y: y - 9, width: bw, height: 18, rx: 4, fill: GRID }), bar, val, line)); return { bar, val, line, o };
  });
  const ball = s("circle", { cx: fx, cy: fy, r: 40, fill: "#fff", stroke: INK, "stroke-width": 3 }), says = s("text", { x: fx, y: fy + 7, "text-anchor": "middle", class: "b", style: "font-size:20px" }); pic.append(ball, says);
  const top = t.opinions.reduce((a, b) => b.weight > a.weight ? b : a), sig = v => 1 / (1 + Math.exp(-v));
  return {
    el: pic, ms: 4600,
    steps: [`Five different models give their opinion, from ${pct(Math.min(...t.opinions.map(o => o.risk)))} to ${pct(Math.max(...t.opinions.map(o => o.risk)))}.`, `A sixth model learned how much to trust each one (thicker line, more weight). It trusts ${BASE_NAMES[top.model]} the most.`, `Together they give a risk of ${pct(t.end, 1)}.`],
    at: p => {
      let sum = t.intercept;
      parts.forEach((q, i) => { const a = ease(part(p, i * .08, .2 + i * .08)), b = ease(part(p, .55 + i * .05, .75 + i * .05)); q.bar.setAttribute("width", bw * q.o.risk * a); q.val.setAttribute("opacity", a); q.line.setAttribute("stroke-dashoffset", 1 - b); q.line.style.visibility = b ? "visible" : "hidden"; sum += q.o.risk * q.o.weight * b; });
      const on = p > .56, r = sig(sum); ball.setAttribute("fill", on ? riskCss(r) : "#fff"); says.textContent = on ? pct(r) : "?"; says.style.fill = on && r > .45 ? "#fff" : INK;
      return { risk: on ? r : null, step: p < .5 ? 1 : p < 1 ? 2 : 3 };
    },
  };
};

const HOW = { tree: "One tree: the patient walks down the questions", forest: "Many trees vote, one after the other", boosting: "Small trees correct each other", linear: "Every measurement pushes the score", stacking: "Five opinions, combined by a sixth model" };

/* ------------------------------------------------------------------------------------------- room */
Stage.decide = ({ source, info }) => {
  const { setup } = source, feats = setup.features, col = {}; let all = false, timer, ask = 0;
  feats.forEach(f => f.columns.forEach((c, k) => { col[c] = { f, k }; }));
  const best = setup.best, first = Math.max(0, setup.patients.findIndex(p => p.title === "On the edge")), st = { i: first, values: { ...setup.patients[first].values }, model: best, limit: .5, res: null, map: null, changed: false, others: true };
  const text = (f, v) => v == null ? "not measured" : f.kind === "number" ? nice(v) : f.option_labels[v];
  const ctx = {
    info, col, limit: () => st.limit, show: f => text(f, st.values[f.name]),
    ask: (c, thr, yes) => { const { f, k } = col[c]; if (f.kind !== "number") return [`${f.label}: ${f.option_labels[f.kind === "category" ? k : 1]}`, !yes]; const v = +thr.toFixed(6); return [f.step === 1 ? `${f.label} below ${nice(Math.floor(v) + 1)}` : `${f.label} up to ${nice(v)}`, yes]; },
    has: (c, v) => { const { f } = col[c]; return st.values[f.name] == null ? `not measured, so the usual value is used` : `it is ${text(f, st.values[f.name])}`; },
  };
  const left = h("div", { class: "stack" }), mid = h("section", { class: "room" }), right = h("section", { class: "room mapbox" }), minis = h("section", { class: "wide" }), why = room("Why this risk"), lim = room("Where do we put the limit?");
  const el = h("div", { class: "desk" }, h("div", { class: "wide row", style: "justify-content:space-between" }, h("h2", { text: "Decide for one patient" }), h("p", { class: "quiet", text: `${MODEL[best].name} was chosen. The other models are here to compare.` })), minis, left, mid, right, h("div", { class: "two under" }, why, lim));
  const name = m => MODEL[m].name;

  /* ---- patient */
  function drawPatient() {
    const list = h("div", { class: "patients" }, setup.patients.map((p, i) => h("button", { type: "button", class: "pick", "aria-pressed": String(i === st.i && !st.changed), onclick: () => { st.i = i; st.values = { ...p.values }; st.changed = false; drawPatient(); load(true); } }, h("b", { text: p.title }), h("span", { text: `In reality: ${p.sick ? info.sick : info.healthy}` }))));
    const fields = (all ? feats : feats.slice(0, 6)).map(f => {
      const v = st.values[f.name], id = "f-" + f.name.replace(/\W/g, "_"), set = x => { st.values[f.name] = x; st.changed = true; list.querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", "false")); later(); };
      if (f.kind === "number") { const out = h("output", { text: text(f, v) }); return h("div", { class: "field" }, h("label", { for: id }, f.label, out), h("input", { id, type: "range", min: f.min, max: f.max, step: f.step, value: v ?? f.default, disabled: !source.edit, oninput: e => { out.textContent = nice(+e.target.value); set(+e.target.value); } })); }
      return h("div", { class: "field" }, h("label", { for: id }, f.label), h("select", { id, disabled: !source.edit, onchange: e => set(e.target.value === "" ? null : +e.target.value) }, v == null ? h("option", { value: "", selected: true, text: "not measured" }) : null, f.option_labels.map((o, k) => h("option", { value: k, selected: k === v, text: o }))));
    });
    put(left, room("Real patients from the test", list), room("Change the measurements", source.edit ? null : h("p", { class: "quiet", text: "This is the recording. To change values, open the site from Docker at localhost:8000." }), ...fields, feats.length > 6 ? h("button", { type: "button", class: "link", style: "margin-top:.7rem", onclick: () => { all = !all; drawPatient(); }, text: all ? "Show fewer" : `Show all ${feats.length} measurements` }) : null));
  }

  /* ---- decision of the selected model */
  let now = null;
  const verdict = r => r == null ? "" : r >= st.limit ? "Send for a check-up" : "No alert";
  const number = h("span", { class: "big num" }), says = h("span", { class: "answer" }), fill = h("div", { style: "height:100%;border-radius:4px" }), mark = h("div", { style: "position:absolute;top:-5px;bottom:-5px;width:3px;background:#c22f30" });
  function setRisk(r) { number.textContent = r == null ? "\u2026" : pct(r); says.textContent = verdict(r); fill.style.width = pct(r || 0, 1); fill.style.background = riskCss(Math.max(.25, r || 0)); mark.style.left = `calc(${pct(st.limit, 1)} - 1px)`; }
  function drawTrace(play) {
    const t = st.res.trace, W = widthOf(mid); now = Trace[t.kind](t, W, ctx);
    const steps = h("ol", { class: "steps" }, now.steps.map(x => h("li", { text: x }))), items = [...steps.children];
    const at = p => { const r = now.at(p); setRisk(p === 1 ? t.probability : r.risk); items.forEach((li, i) => li.classList.toggle("on", i < r.step)); };
    put(mid, h("div", { class: "row", style: "justify-content:space-between" }, h("div", {}, h("h3", {}, h("i", { class: "key", style: `background:${MODEL[t.model].c}` }), name(t.model)), h("p", { class: "quiet", text: t.model === "AdaBoost" ? "Small trees vote, and the best ones count more" : HOW[t.kind] })), h("button", { type: "button", class: "btn", onclick: () => animate("trace", now.ms, at), text: "Play again" })),
      h("div", { class: "row", style: "margin:.6rem 0 .5rem;gap:.4rem 1rem" }, number, says), h("div", { style: "position:relative;height:14px;background:var(--grid);border-radius:4px;margin-bottom:1rem", title: "Risk, with the limit in red" }, fill, mark), now.el, steps);
    if (play) animate("trace", now.ms, at); else { animate("trace", 1, () => 0); at(1); }
  }

  /* ---- 2D map */
  const [mc, mg] = (() => { const c = h("canvas", { role: "img", "aria-label": "Map of the risk for two measurements" }); return [c, c.getContext("2d")]; })(); let shown = null, dot = null;
  const F = n => feats.find(f => f.name === n), small = h("canvas");
  function cells(nx, ny, v) { small.width = nx; small.height = ny; const g = small.getContext("2d"), px = g.createImageData(nx, ny); for (let i = 0; i < nx * ny; i++) px.data.set([...risk(v(i)), 255], ((ny - 1 - Math.floor(i / nx)) * nx + i % nx) * 4); g.putImageData(px, 0, 0); return small; }
  function drawMap(p = 1, from = null) {
    const m = st.map, W = widthOf(right), S = W - 52, { nx, ny } = m, k = Math.min(2, devicePixelRatio || 1), to = m.risk[st.model], cw = S / nx, ch = S / ny, X_ = F(m.x), Y_ = F(m.y);
    if (mc.width !== Math.round(W * k)) { mc.width = Math.round(W * k); mc.height = Math.round((S + 30) * k); mc.style.width = W + "px"; mc.style.height = S + 30 + "px"; }
    mg.setTransform(k, 0, 0, k, 0, 0); mg.clearRect(0, 0, W, S + 30); mg.save(); mg.translate(48, 4);
    const v = i => (from ? between(from[i], to[i], p) : to[i]) / 100, px = u => (u - m.x_range[0]) / (m.x_range[1] - m.x_range[0]) * S, py = u => S - (u - m.y_range[0]) / (m.y_range[1] - m.y_range[0]) * S;
    mg.imageSmoothingEnabled = false; mg.drawImage(cells(nx, ny, v), 0, 0, S, S);
    mg.strokeStyle = "#c22f30"; mg.lineWidth = 2.5; mg.beginPath();
    for (let r = 0; r < ny; r++) for (let c = 0; c < nx; c++) { const a = v(r * nx + c) >= st.limit; if (c + 1 < nx && a !== v(r * nx + c + 1) >= st.limit) { mg.moveTo((c + 1) * cw, S - r * ch); mg.lineTo((c + 1) * cw, S - (r + 1) * ch); } if (r + 1 < ny && a !== v((r + 1) * nx + c) >= st.limit) { mg.moveTo(c * cw, S - (r + 1) * ch); mg.lineTo((c + 1) * cw, S - (r + 1) * ch); } }
    mg.stroke();
    if (st.others) { const X = setup.test.x[m.x], Y = setup.test.x[m.y], every = Math.ceil(X.length / 160), rnd = seeded(3), jit = f => f.kind === "number" ? 0 : (rnd() - .5) * .6; mg.lineWidth = 1.5; X.forEach((a, i) => { if (i % every || a == null || Y[i] == null) return; const cx = px(a + jit(X_)), cy = py(Y[i] + jit(Y_)); if (cx < 0 || cx > S || cy < 0 || cy > S) return; const sick = setup.test.y[i]; mg.beginPath(); mg.arc(cx, cy, 3.6, 0, 7); mg.fillStyle = sick ? INK : "#fff"; mg.strokeStyle = sick ? "#fff" : INK; mg.fill(); mg.stroke(); }); }
    const a = st.values[m.x] ?? F(m.x).default, b = st.values[m.y] ?? F(m.y).default, goal = [Math.min(S, Math.max(0, px(a))), Math.min(S, Math.max(0, py(b)))], old = from && dot || goal, q = [between(old[0], goal[0], p), between(old[1], goal[1], p)]; if (p === 1) dot = goal;
    mg.beginPath(); mg.arc(q[0], q[1], 9, 0, 7); mg.fillStyle = PATIENT; mg.fill(); mg.lineWidth = 3; mg.strokeStyle = INK; mg.stroke();
    if (Y_.kind !== "number") { mg.textAlign = "left"; mg.font = "600 13px Overpass, 'Segoe UI', sans-serif"; mg.lineWidth = 4; mg.strokeStyle = "rgba(255,255,255,.85)"; mg.fillStyle = INK; mg.lineJoin = "round"; Y_.option_labels.forEach((t, i) => { const y = Math.min(S - 4, py(i) + (ny < 8 ? -ch / 2 + 18 : 4)); mg.strokeText(t, 6, y); mg.fillText(t, 6, y); }); }
    mg.restore();
    mg.fillStyle = INK2; mg.font = "13px Overpass, 'Segoe UI', sans-serif";
    [0, .5, 1].forEach(e => { mg.textAlign = e === 0 ? "left" : e === 1 ? "right" : "center"; mg.fillText(nice(between(...m.x_range, e)), 48 + e * S, S + 22); mg.textAlign = "right"; if (Y_.kind === "number") mg.fillText(nice(between(...m.y_range, e)), 42, 4 + S - e * S + (e === 1 ? 11 : e === 0 ? 0 : 5)); });
  }
  const spot = e => { const m = st.map, r = mc.getBoundingClientRect(), S = r.width - 52, u = Math.min(1, Math.max(0, (e.clientX - r.left - 48) / S)), w = Math.min(1, Math.max(0, 1 - (e.clientY - r.top - 4) / S)); return { u, w, x: between(...m.x_range, u), y: between(...m.y_range, w), risk: m.risk[st.model][Math.min(m.ny - 1, Math.floor(w * m.ny)) * m.nx + Math.min(m.nx - 1, Math.floor(u * m.nx))] / 100 }; };
  const near = (f, v) => f.kind === "number" ? v : Math.min((f.kind === "category" ? f.option_labels.length : 2) - 1, Math.max(0, Math.round(v)));
  const move = e => { const q = spot(e), m = st.map; for (const [n, v] of [[m.x, q.x], [m.y, q.y]]) { const f = F(n); st.values[n] = f.kind === "number" ? +(Math.round(v / f.step) * f.step).toFixed(4) : near(f, v); } st.changed = true; dot = null; drawMap(); drawPatient(); later(); };
  let drag = false;
  mc.addEventListener("pointerdown", e => { if (!source.edit) return; drag = true; mc.setPointerCapture(e.pointerId); move(e); });
  mc.addEventListener("pointermove", e => { const q = spot(e), m = st.map; tipAt(e, `${F(m.x).label}: ${text(F(m.x), near(F(m.x), q.x))}\n${F(m.y).label}: ${text(F(m.y), near(F(m.y), q.y))}\nRisk ${pct(q.risk)}`); if (drag) move(e); });
  mc.addEventListener("pointerup", () => { drag = false; }); mc.addEventListener("pointerleave", tipOff);
  function drawMapBox() {
    const m = st.map, x = F(m.x), y = F(m.y);
    put(right, h("h3", { text: `Map of the risk: ${name(st.model)}` }), h("p", { class: "quiet", style: "margin-bottom:.5rem", text: `Up: ${y.label}. Right: ${x.label}. The rest of the patient does not change.` }), mc,
      h("div", { class: "row", style: "margin:.6rem 0 .5rem;font-size:.9rem;flex-wrap:nowrap" }, h("span", { text: "0%" }), h("div", { style: `flex:1;height:12px;border-radius:3px;background:linear-gradient(90deg,${RAMP.map(c => `rgb(${c})`).join(",")})` }), h("span", { text: "100% risk" })),
      h("p", { class: "legend" }, h("span", {}, h("i", { class: "dot-you" }), "this patient"), h("span", {}, h("i", { style: "background:#c22f30;height:4px;border-radius:0;vertical-align:4px" }), "the limit"), h("span", {}, h("i", { class: "dot-sick" }), info.sick), h("span", {}, h("i", { class: "dot-well" }), info.healthy)),
      h("label", { class: "quiet", style: "display:block;margin-top:.5rem;font-size:.92rem" }, h("input", { type: "checkbox", checked: st.others, onchange: e => { st.others = e.target.checked; drawMap(); } }), " Show other test patients (their other measurements differ)"),
      source.edit ? h("p", { class: "quiet", style: "margin-top:.4rem;font-size:.92rem", text: "Drag the yellow dot to change the patient." }) : null);
    const from = shown && shown.length === m.risk[st.model].length ? shown : null; shown = m.risk[st.model];
    animate("map", from ? 550 : 1, p => drawMap(p, from));
  }
  function drawMinis() {
    const m = st.map, S = 102;
    put(minis, h("h3", { style: "margin-bottom:.6rem", text: "Same patient, 8 models: click one to see how it decides" }), h("div", { class: "models" }, setup.models.map(k => {
      const c = h("canvas", { width: 2 * S, height: 2 * S, "aria-hidden": "true" }), g = c.getContext("2d"), a = st.values[m.x] ?? F(m.x).default, b = st.values[m.y] ?? F(m.y).default, r = st.res.risks[k];
      g.scale(2, 2); g.imageSmoothingEnabled = false; g.drawImage(cells(m.nx, m.ny, i => m.risk[k][i] / 100), 0, 0, S, S);
      g.beginPath(); g.arc(Math.min(S - 6, Math.max(6, (a - m.x_range[0]) / (m.x_range[1] - m.x_range[0]) * S)), Math.min(S - 6, Math.max(6, S - (b - m.y_range[0]) / (m.y_range[1] - m.y_range[0]) * S)), 5, 0, 7); g.fillStyle = PATIENT; g.fill(); g.strokeStyle = INK; g.lineWidth = 2; g.stroke();
      return h("button", { type: "button", class: "mini", style: `--c:${MODEL[k].c}`, "aria-pressed": String(k === st.model), onclick: () => { st.model = k; load(true); } }, h("b", { text: name(k) }), h("span", { text: pct(r) }), c);
    })));
  }

  /* ---- reasons */
  function drawWhy() {
    const { base, reasons } = st.res.why, end = st.res.trace.probability, big = reasons.filter(r => Math.abs(r.impact) >= .002).slice(0, 7), W = widthOf(why), L = Math.min(230, W * .42), R = W - 58, lane = 30;
    const rows = big.map(r => ({ f: F(r.name), v: r.impact })), rest = end - base - big.reduce((a, r) => a + r.impact, 0); if (Math.abs(rest) >= .002) rows.push({ rest: true, v: rest });
    let c = base; rows.forEach(r => { r.a = c; c += r.v; r.b = c; });
    const pts = [base, end, ...rows.map(r => r.b)], lo = Math.max(0, Math.min(...pts) - .05), hi = Math.min(1, Math.max(...pts) + .05), x = v => L + (v - lo) / (hi - lo) * (R - L), H = (rows.length + 2) * lane, pic = svg(W, H, "Impact of each measurement on the risk");
    const line = (i, t, v, bold) => [s("text", { x: L - 10, y: i * lane + 20, "text-anchor": "end", class: bold ? "b" : "", text: t }), v != null ? s("circle", { cx: x(v), cy: i * lane + 15, r: 7, fill: bold ? PATIENT : "#fff", stroke: INK, "stroke-width": 2.5 }) : null, v != null ? s("text", { x: x(v) + 14, y: i * lane + 20, class: "b", text: pct(v) }) : null].filter(Boolean);
    pic.append(...line(0, "Average patient", base)); const bars = [];
    rows.forEach((r, i) => { const t = r.rest ? "Everything else" : `${r.f.label}: ${text(r.f, st.values[r.f.name])}`, b = s("rect", { y: (i + 1) * lane + 7, height: 16, rx: 3, fill: r.v >= 0 ? UP : DOWN }), n = s("text", { y: (i + 1) * lane + 20, x: Math.max(x(r.a), x(r.b)) + 6, class: "ax", text: signed(100 * r.v) }); bars.push([b, r]);
      pic.append(s("g", hover(`${t}\n${signed(100 * r.v)} points of risk`), s("rect", { x: 0, y: (i + 1) * lane, width: W, height: lane, fill: "transparent" }), s("text", { x: L - 10, y: (i + 1) * lane + 20, "text-anchor": "end", text: clip(t, L - 10) }), b, n)); });
    pic.append(...line(rows.length + 1, "This patient", end, true));
    put(why, h("h3", { text: `Why ${pct(end)} and not the average?` }), pic, h("p", { class: "quiet", text: "Each bar is what one measurement adds (dark) or removes (light), in points. It explains the model, not the disease." }));
    animate("why", 900, p => bars.forEach(([b, r], i) => { const f = ease(part(p, i * .07, .5 + i * .07)), to = between(r.a, r.b, f); b.setAttribute("x", Math.min(x(r.a), x(to))); b.setAttribute("width", Math.max(1, Math.abs(x(to) - x(r.a)))); }));
  }

  /* ---- limit */
  function drawLimit() {
    const p = setup.test.p[st.model], y = setup.test.y, sick = y.filter(Boolean).length, well = y.length - sick, W = widthOf(lim), H = 214, L = 8, R = W - 8, mid = 106, N = 25, bin = v => Math.min(N - 1, Math.floor(v * N)), up = Array(N).fill(0), dn = Array(N).fill(0), moved = Math.abs(setup.threshold - .5) > .004;
    p.forEach((v, i) => { if (y[i]) up[bin(v)] += 1 / sick; else dn[bin(v)] += 1 / well; });
    const max = Math.max(...up, ...dn), bw = (R - L) / N, x = v => L + v * (R - L), pic = svg(W, H, "Test patients by risk, sick above, healthy below"), rects = [];
    for (let i = 0; i < N; i++) for (const [a, sgn] of [[up[i], 1], [dn[i], 0]]) if (a) { const k = a / max * 84, r = s("rect", { x: L + i * bw + 1, width: bw - 2, y: sgn ? mid - 2 - k : mid + 2, height: k, rx: 2, "stroke-width": 1.5, ...hover(`${Math.round(a * (sgn ? sick : well))} ${sgn ? info.sick : info.healthy}\nrisk from ${pct(i / N)} to ${pct((i + 1) / N)}`) }); rects.push([r, i, sgn]); pic.append(r); }
    const cut = s("line", { y1: 8, y2: H - 22, stroke: "#c22f30", "stroke-width": 3 }), you = s("circle", { cx: x(st.res.trace.probability), cy: mid, r: 8, fill: PATIENT, stroke: INK, "stroke-width": 2.5, ...hover("this patient") });
    pic.append(cut, you, s("text", { x: L, y: 14, class: "ax", text: info.sick }), s("text", { x: R, y: H - 28, "text-anchor": "end", class: "ax", text: info.healthy }), ...[0, .5, 1].map(v => s("text", { x: x(v), y: H - 4, "text-anchor": v === 0 ? "start" : v === 1 ? "end" : "middle", class: "ax", text: pct(v) })));
    const miss = h("p", { class: "answer" }), alarm = h("p", { class: "answer" }), out = h("output", { class: "num" }), range = h("input", { type: "range", id: "limit", min: .01, max: .99, step: .01, value: st.limit, oninput: e => { st.limit = +e.target.value; set(); drawMap(); setRisk(st.res.trace.probability); if (now.setLimit) now.setLimit(st.limit); } });
    const set = () => {
      const m = p.filter((v, i) => y[i] && v < st.limit).length, f = p.filter((v, i) => !y[i] && v >= st.limit).length; out.textContent = pct(st.limit); miss.textContent = `${m} of ${sick} sick patients missed`; alarm.textContent = `${f} of ${well} false alarms`; cut.setAttribute("x1", x(st.limit)); cut.setAttribute("x2", x(st.limit));
      rects.forEach(([r, i, sgn]) => { const over = (i + .5) / N >= st.limit, wrong = sgn ? !over : over; r.setAttribute("fill", wrong ? (sgn ? "#c22f30" : "#f3c9c8") : sgn ? INK : "#fff"); r.setAttribute("stroke", wrong ? "#c22f30" : INK); });
    };
    put(lim, h("h3", { text: "Where do we put the limit?" }), h("p", { class: "quiet", text: `Above the limit, the patient is sent for a check-up. These are the ${int(y.length)} test patients, scored by ${name(st.model)}. Red means a mistake.` }), h("div", { class: "row", style: "gap:.2rem 1.6rem;margin:.6rem 0" }, miss, alarm), pic, h("div", { class: "field", style: "border:0" }, h("label", { for: "limit" }, "Limit", out), range),
      h("div", { class: "row" }, h("button", { type: "button", class: "btn", onclick: () => jump(.5), text: "Usual limit, 50%" }), st.model === best && moved ? h("button", { type: "button", class: "btn", onclick: () => jump(setup.threshold), text: `Our limit, ${pct(setup.threshold)}` }) : null),
      h("p", { class: "quiet", style: "margin-top:.6rem", text: st.model !== best ? `Our own limit was calculated for ${name(best)} only.` : moved ? "Our limit was chosen on the training group, to find at least 90% of the sick patients. The price is more false alarms." : "Here the usual limit already finds at least 90% of the sick patients of the training group, so we keep it." }));
    const jump = v => { const a = st.limit; animate("limit", 500, q => { st.limit = between(a, v, ease(q)); range.value = st.limit; set(); drawMap(); setRisk(st.res.trace.probability); if (now.setLimit) now.setLimit(st.limit); }); };
    set();
  }

  /* ---- loading: the last request wins */
  const rest = () => JSON.stringify(Object.entries(st.values).filter(([k]) => !setup.axes.includes(k)));   // the map depends on everything but its two axes
  function later() { clearTimeout(timer); timer = setTimeout(() => load(false), 160); }
  async function load(play) {
    const id = ++ask, i = st.changed ? null : st.i, key = i == null ? rest() : "p" + i;
    try {
      const [res, map] = await Promise.all([source.decide(st.values, st.model, i), key !== st.key ? source.map({ ...st.values }, i) : st.map]);
      if (id !== ask || !el.isConnected) return; st.res = res; st.map = map; st.key = key;
      drawTrace(play); drawMapBox(); drawMinis(); drawWhy(); drawLimit();
    } catch (e) { if (id === ask) put(mid, h("h3", { text: "The models did not answer" }), h("p", { text: `${e.message}. Check that the ml-api container is running, then choose a patient again.` })); }
  }
  el.play = async () => { drawPatient(); put(mid, h("p", { class: "quiet wait", text: "Loading the 8 models" })); await load(true); };
  return el;
};
