/* The rooms before the decision. Each function draws one step from the events of a run (real numbers only). */
"use strict";
const Stage = {};
const shell = (title, say, ...right) => h("div", { class: "stage" }, h("div", { class: "say" }, h("h2", { text: title }), ...say), h("div", { class: "stack" }, ...right));

/* ------------------------------------------------------------------------------------------ clean */
const RULES = {
  duplicates: ["Remove repeated patients", "If the same patient sits in training and in the test, the model remembers the answer and its score looks better than it is."],
  missing: ["Find hidden gaps", "Some files write 0 or an impossible code where nobody measured. We mark those cells as missing, so the model does not learn a false value."],
  leak: ["Remove columns that give the answer away", "These columns are only known after the diagnosis. A model that uses them looks perfect and is useless for a new patient."],
  label: ["Set what 1 means", "In our project 1 is always the condition we look for, so missed patients are counted the same way everywhere."],
  text: ["Tidy the text", "\"Yes\", \"yes\" and \" yes\" must become one answer."],
  column: ["Drop columns with no medical meaning", "Row numbers and identifiers can only confuse a model."],
  other: ["Other change", ""],
};
const readable = t => t.replace(/`/g, "").replace(/->/g, "→").replace(/\bNaN\b/g, "missing");

Stage.clean = ({ data: d, info }) => {
  const count = h("p", { class: "big num", text: int(d.raw_rows) }), under = h("p", { class: "quiet", text: "rows in the raw file" });
  const box = room("Each dot is one row of the file"), miss = room(null);
  const el = shell("Clean the data", [
    h("div", {}, count, under),
    h("p", { text: d.removed ? `${plural(d.removed, "row")} of ${int(d.raw_rows)} leave the file: ${d.removed > d.raw_rows / 2 ? "more than half of it was repeated." : "repeated or unusable."}` : "Every row stays: this file has no repeated patient." }),
    h("div", {}, ...d.rules.map(r => h("details", {}, h("summary", { text: RULES[r.kind][0] }), h("p", { text: RULES[r.kind][1] }), h("p", { class: "raw", text: `In this file: ${readable(r.text)}.` })))),
  ], box, d.missing.length ? miss : null);
  el.play = async () => {
    const W = widthOf(box), H = Math.min(400, Math.max(250, innerHeight - 420)), n = d.raw_rows, keep = d.rows;
    const [c, g] = canvas(W, H, `${n} rows in the raw file, ${keep} after cleaning`);
    box.append(c);
    const grid = m => { const cell = Math.sqrt(W * H / m), cols = Math.max(1, Math.floor(W / cell)); let size = Math.min(W / cols, H / Math.ceil(m / cols)); size = Math.min(size, 26); return { size, cols: Math.floor(W / size) }; };
    const a = grid(n), b = a, rnd = seeded(n), gone = new Uint8Array(n);
    for (let k = 0; k < n - keep;) { const i = Math.floor(rnd() * n); if (!gone[i]) { gone[i] = 1; k++; } }
    const to = new Int32Array(n); let j = 0;
    for (let i = 0; i < n; i++) to[i] = gone[i] ? -1 : j++;
    const at = (o, i) => [(i % o.cols + .5) * o.size, (Math.floor(i / o.cols) + .5) * o.size];
    const ok = await animate("stage", d.removed ? 4200 : 1500, p => {
      g.clearRect(0, 0, W, H);
      const show = part(p, 0, .18), out = part(p, .28, .58), move = ease(part(p, .6, .95));
      if (move) { g.globalAlpha = move; g.fillStyle = GRID; for (let i = keep; i < n; i++) { const [x, y] = at(a, i); g.beginPath(); g.arc(x, y, a.size * .36, 0, 7); g.fill(); } }
      for (let i = 0; i < n * show; i++) {
        const [x0, y0] = at(a, i);
        if (gone[i]) {
          if (out >= 1) continue;
          g.globalAlpha = 1 - out; g.fillStyle = "#c22f30";
          g.beginPath(); g.arc(x0, y0 + out * 34, a.size * .36 * (1 - out * .5), 0, 7); g.fill();
        } else {
          const [x1, y1] = at(b, to[i]);
          g.globalAlpha = 1; g.fillStyle = ACCENT;
          g.beginPath(); g.arc(x0 + (x1 - x0) * move, y0 + (y1 - y0) * move, (a.size + (b.size - a.size) * move) * .36, 0, 7); g.fill();
        }
      }
      g.globalAlpha = 1;
      count.textContent = int(n - (n - keep) * out);
      under.textContent = out > 0 && d.removed ? "different patients left" : "rows in the raw file";
    });
    if (!ok) return;
    under.textContent = "patients to learn from";
    if (d.removed) box.append(h("p", { class: "legend" }, h("span", {}, h("i", { style: `background:${ACCENT}` }), "kept"), h("span", {}, h("i", { style: `background:${RULE}` }), "removed")));
  };
  if (d.missing.length) {
    const hidden = d.missing.some(m => m.after - m.before > .2);
    miss.append(h("h3", { text: hidden ? "Missing values, including the hidden ones we found" : "Missing values" }));
    const max = Math.max(...d.missing.map(m => m.after), 1), L = 230, R = 560, bh = 26;
    const x = v => L + v / max * (R - L);
    miss.append(svg(R + 70, d.missing.length * bh + 6, "Share of missing values per measurement", ...d.missing.map((m, i) => s("g", hover(`${m.name}\n${m.before}% looked empty in the raw file\n${m.after}% is really missing`),
      s("rect", { x: 0, y: i * bh, width: R + 70, height: bh, fill: "transparent" }),
      s("text", { x: L - 10, y: i * bh + 18, "text-anchor": "end", text: m.name }),
      s("rect", { x: L, y: i * bh + 6, width: Math.max(2, x(m.after) - L), height: 14, rx: 3, fill: "#8ac0c3" }),
      m.before > 0 ? s("rect", { x: L, y: i * bh + 6, width: Math.max(2, x(Math.min(m.before, m.after)) - L), height: 14, rx: 3, fill: ACCENT }) : null,
      s("text", { x: x(m.after) + 8, y: i * bh + 18, class: "ax", text: `${m.after}%` })))),
      h("p", { class: "legend" }, h("span", {}, h("i", { style: `background:${ACCENT}` }), "empty in the raw file"), h("span", {}, h("i", { style: "background:#8ac0c3" }), "hidden, found by our cleaning")));
  }
  return el;
};

/* ------------------------------------------------------------------------------------------ check */
Stage.check = ({ data: d }) => {
  const kept = d.columns.filter(c => c.status === "kept"), out = d.columns.filter(c => c.status !== "kept");
  const leaks = out.filter(c => c.why === "leak"), detail = h("div", { "aria-live": "polite" });
  const seen = new Set(d.reviewed.map(r => r.name)), order = d.columns.map((c, i) => [c, i]);
  const step = Math.min(110, 2200 / d.columns.length);
  const show = (c, btn) => {
    btn.parentNode.querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", String(b === btn)));
    if (c.why === "identifier") return detail.replaceChildren(h("p", { text: `"${c.name}" only numbers the rows. It says nothing about the patient.` }));
    const W = 330, x = v => 10 + (v - .5) / .5 * (W - 20);
    detail.replaceChildren(h("p", { text: c.alone > .6 ? `With "${c.name}" alone, you can already ${c.alone > .9 ? "almost read the answer" : "guess part of the answer"}. A new patient would not have it yet.` : `"${c.name}" gives little away, but a new patient would not have it yet.` }),
      svg(W, 62, `Score of this column alone: ${f3(c.alone)}`, s("line", { x1: 10, x2: W - 10, y1: 30, y2: 30, stroke: RULE, "stroke-width": 6, "stroke-linecap": "round" }),
        s("line", { x1: 10, x2: x(c.alone), y1: 30, y2: 30, stroke: "#c22f30", "stroke-width": 6, "stroke-linecap": "round" }),
        s("circle", { cx: x(c.alone), cy: 30, r: 7, fill: "#c22f30", stroke: "#fff", "stroke-width": 2 }),
        s("text", { x: Math.max(40, Math.min(W - 50, x(c.alone))), y: 16, "text-anchor": "middle", class: "b", text: `AUC ${c.alone.toFixed(2)}` }),
        s("text", { x: 10, y: 54, class: "ax", text: "0.5 coin toss" }), s("text", { x: W - 10, y: 54, "text-anchor": "end", class: "ax", text: "1.0 perfect" })));
  };
  const el = shell("Check for cheating", [
    h("p", { text: "A column must not contain the answer. Each one passes a gate before any model sees it." }),
    h("p", { text: leaks.length ? `${plural(leaks.length, "column is", "columns are")} only known after the diagnosis, or because of it, so ${leaks.length === 1 ? "it is" : "they are"} rejected. Click one to see how much of the answer it gives away.` : out.length ? "No column gives the answer away here. Only a row number was dropped." : "No column gives the answer away in this file: all of them pass." }),
    d.notes.length ? h("details", {}, h("summary", { text: "What we know about this file" }), ...d.notes.map(n => h("p", { text: readable(n) + "." }))) : null,
  ], h("div", { class: "gate" },
    room(`Allowed in: ${kept.length}`, h("div", { class: "chips" }, order.filter(([c]) => c.status === "kept").map(([c, i]) => h("span", { class: "chip" + (seen.has(c.name) ? " seen" : ""), style: `animation-delay:${i * step}ms`, title: (d.reviewed.find(r => r.name === c.name) || {}).why, text: c.name })))),
    room(`Rejected: ${out.length}`, h("div", { class: "chips" }, order.filter(([c]) => c.status !== "kept").map(([c, i]) => h("button", { type: "button", class: "chip", "aria-pressed": "false", style: `animation-delay:${i * step}ms`, onclick: e => show(c, e.currentTarget), text: c.name }))),
      out.length ? null : h("p", { class: "quiet", text: "Nothing to reject." }), h("div", { style: "height:.8rem" }), detail)));
  const solo = d.columns.filter(c => c.alone != null).sort((a, b) => b.alone - a.alone), top = solo.slice(0, 14);
  const graph = room("How well does each column guess the answer alone?"); if (top.length) $(".stack", el).append(graph);
  const bars = () => {
    const W = widthOf(graph, 420), L = Math.min(230, W * .4), R = W - 120, lane = 25, x = v => L + (v - .5) / .5 * (R - L), H = top.length * lane + 24, fills = [];
    const pic = svg(W, H, "ROC AUC of each column alone", ...[.5, .6, .7, .8, .9, 1].map(t => [s("line", { x1: x(t), x2: x(t), y1: 0, y2: H - 22, stroke: GRID }), s("text", { x: x(t), y: H - 5, "text-anchor": "middle", class: "ax", text: t === .5 ? "coin toss" : t === 1 ? "perfect" : t.toFixed(1) })]),
      ...top.map((c, i) => { const bad = c.status !== "kept", b = s("rect", { x: L, y: i * lane + 5, height: 14, rx: 3, width: 0, fill: bad ? "#c22f30" : ACCENT }); fills.push([b, c]); return s("g", hover(`${c.name}\nAUC alone: ${f3(c.alone)}\n${bad ? "rejected" : seen.has(c.name) ? "checked by hand, allowed" : "allowed"}`), s("rect", { x: 0, y: i * lane, width: W, height: lane, fill: "transparent" }), s("text", { x: L - 10, y: i * lane + 17, "text-anchor": "end", text: clip(c.name, L - 10) }), b, s("text", { x: x(c.alone) + 8, y: i * lane + 17, class: "ax", text: c.alone.toFixed(2) + (bad ? ", rejected" : "") })); }));
    graph.append(pic, solo.length > top.length ? h("p", { class: "quiet", text: `${solo.length - top.length} weaker columns are not drawn.` }) : "", h("p", { class: "quiet", text: "A high score is not a problem by itself, because a good measurement helps. A column is rejected when it is only known after the diagnosis." }));
    return animate("stage", 1300, p => fills.forEach(([b, c], i) => b.setAttribute("width", Math.max(2, (x(c.alone) - L) * ease(part(p, i * .03, .5 + i * .03))))));
  };
  el.play = async () => { if (top.length) await bars(); await wait(900); const b = $("button.chip", el); if (b && leaks.length && !detail.childElementCount) { const best = [...el.querySelectorAll("button.chip")].find(x => x.textContent === leaks.reduce((a, c) => c.alone > a.alone ? c : a).name); (best || b).click(); } };
  return el;
};

/* ------------------------------------------------------------------------------------------ split */
Stage.split = ({ data: d, info }) => {
  const n = d.train.sick + d.train.healthy, m = d.test.sick + d.test.healthy, box = room(null), share = g => pct(g.sick / (g.sick + g.healthy));
  const el = shell("Hide some patients", [
    h("p", { text: `The models learn from ${int(n)} patients. The other ${int(m)} stay hidden until the end, like an exam nobody has seen.` }),
    h("p", { text: `Both groups have the same share of "${info.sick}": ${share(d.train)} and ${share(d.test)}.` }),
    h("p", { class: "legend" }, h("span", {}, h("i", { class: "dot-sick" }), info.sick), h("span", {}, h("i", { class: "dot-well" }), info.healthy)),
  ], box, room("Practice exams inside the training group",
    h("div", { class: "row", style: "align-items:flex-start;gap:1.4rem" }, svg(300, 118, "Five rounds, each one hides a different fifth", ...[0, 1, 2, 3, 4].flatMap(r => [0, 1, 2, 3, 4].map(k => s("rect", { x: k * 60, y: r * 23, width: 56, height: 18, rx: 3, fill: k === r ? PATIENT : "#b9d3d6" })))),
      h("p", { style: "flex:1;min-width:200px", text: `Every model is scored ${d.folds} times. Each round learns on four parts and is marked on the yellow one. The average of the ${d.folds} marks chooses the model.` }))));
  el.play = async () => {
    const W = widthOf(box), H = 290, total = n + m, [c, g] = canvas(W, H, `${n} patients for training, ${m} for the test`);
    box.append(h("div", { class: "row", style: `justify-content:space-between;width:${W}px;max-width:100%` }, h("h3", { text: `Training: ${int(n)}` }), h("h3", { text: `Test: ${int(m)}` })), c);
    const gap = 46, wTrain = (W - gap) * .8, wTest = W - gap - wTrain;
    const size = Math.min(22, Math.sqrt(wTrain * H / n) * .97, Math.sqrt(wTest * H / m) * .93), all = Math.min(22, Math.sqrt(W * H / total) * .97), rnd = seeded(total);
    const people = [...Array(d.train.sick).fill([1, 0]), ...Array(d.train.healthy).fill([0, 0]), ...Array(d.test.sick).fill([1, 1]), ...Array(d.test.healthy).fill([0, 1])].map(v => ({ v, k: rnd() })).sort((a, b) => a.k - b.k);
    const cols = Math.floor(W / all), c1 = Math.max(1, Math.floor(wTrain / size)), c2 = Math.max(1, Math.floor(wTest / size)); let i1 = 0, i2 = 0;
    people.forEach((q, i) => {
      q.x0 = (i % cols + .5) * all; q.y0 = (Math.floor(i / cols) + .5) * all;
      const t = q.v[1], j = t ? i2++ : i1++, cc = t ? c2 : c1;
      q.x1 = (t ? wTrain + gap : 0) + (j % cc + .5) * size; q.y1 = (Math.floor(j / cc) + .5) * size;
    });
    await animate("stage", 2600, p => {
      g.clearRect(0, 0, W, H);
      const e = ease(part(p, .3, 1)), r = (all + (size - all) * e) * .37;
      g.strokeStyle = INK; g.lineWidth = Math.min(1.6, r * .4);
      for (const q of people) {
        g.beginPath(); g.arc(q.x0 + (q.x1 - q.x0) * e, q.y0 + (q.y1 - q.y0) * e, Math.max(.6, r - g.lineWidth / 2), 0, 7);
        if (q.v[0]) { g.fillStyle = INK; g.fill(); } else { g.fillStyle = "#fff"; g.fill(); g.stroke(); }
      }
      g.globalAlpha = part(p, .6, 1); g.strokeStyle = PATIENT; g.lineWidth = 5; g.beginPath(); g.moveTo(wTrain + gap / 2, 4); g.lineTo(wTrain + gap / 2, H - 4); g.stroke(); g.globalAlpha = 1;
    });
  };
  return el;
};

/* ------------------------------------------------------------------------------------------ train */
Stage.train = ({ models, order, running: now }) => {
  let metric = "f1", table = false;
  const box = h("section", { class: "room" }), said = h("p"), el = shell("Train 8 models", [
    said,
    h("p", { text: "Each small dot is one practice exam. The large dot is the average of the five." }),
    h("details", {}, h("summary", { text: "What do the scores mean?" }),
      h("p", { text: "Recall: of the sick patients, how many did the model find?" }), h("p", { text: "Precision: of the patients it flagged, how many are really sick?" }),
      h("p", { text: "F1: one number that balances the two. It chooses the model." }), h("p", { text: "ROC AUC: how well it puts sick patients above healthy ones. 0.5 is a coin toss." })),
  ], box);
  const L = 176, lane = 46, seen = {};
  el.update = (st, run) => {
    models = st; now = run;
    const done = order.filter(m => models[m]).length;
    said.textContent = now ? `${MODEL[now.model].name} is trying ${plural(now.settings, "setting")} to find its best one. ${done} of ${order.length} models are ready.` : done === order.length ? "All 8 models are trained and scored with the same practice exams." : `${done} of ${order.length} models are ready.`;
    el.draw();
  };
  el.draw = () => {
    if (!box.isConnected) return;
    const ready = order.map(m => models[m]).filter(Boolean), W = widthOf(box, 420), R = W - 62;
    const low = Math.min(.9, ...ready.map(r => Math.min(...r.folds[metric]))), lo = Math.max(0, Math.floor((low - .04) * 10) / 10), x = v => L + (v - lo) / (1 - lo) * (R - L);
    const head = h("div", { class: "row", style: "justify-content:space-between;margin-bottom:.8rem" }, tabs(METRIC, metric, k => { metric = k; for (const i in seen) delete seen[i]; el.draw(); }),
      h("button", { type: "button", class: "link", onclick: () => { table = !table; el.draw(); }, text: table ? "Show the graph" : "Show the numbers" }));
    if (table) return box.replaceChildren(head, h("div", { class: "scroll" }, h("table", {}, h("tr", {}, h("th", { text: "Model" }), ...Object.values(METRIC).map(t => h("th", { text: t })), h("th", { text: "Seconds" })),
      ready.map(r => h("tr", {}, h("td", {}, h("i", { class: "key", style: `background:${MODEL[r.model].c}` }), MODEL[r.model].name), ...Object.keys(METRIC).map(k => h("td", { text: f3(r.cv[k]) })), h("td", { text: r.seconds.toFixed(1) }))))));
    const ticks = []; for (let t = lo; t <= 1.0001; t += (1 - lo) > .5 ? .2 : .1) ticks.push(t);
    const H = order.length * lane + 30, best = Math.max(...ready.map(r => r.cv[metric]));
    const pic = svg(W, H, `${METRIC[metric]} of each model`, ...ticks.map(t => [s("line", { x1: x(t), x2: x(t), y1: 0, y2: H - 28, stroke: GRID }), s("text", { x: x(t), y: H - 8, "text-anchor": "middle", class: "ax", text: t.toFixed(1) })]));
    order.forEach((m, i) => {
      const y = i * lane + 22, r = models[m], c = MODEL[m].c;
      const g = s("g", r ? hover(`${MODEL[m].name}\n${METRIC[metric]} ${f3(r.cv[metric])}, from ${f3(Math.min(...r.folds[metric]))} to ${f3(Math.max(...r.folds[metric]))}\nBest setting: ${Object.entries(r.params).map(([k, v]) => `${k.replace("final_estimator__", "")} = ${v ?? "none"}`).join(", ")}`) : {},
        s("rect", { x: 0, y: y - 21, width: W, height: lane - 4, fill: "transparent" }), s("text", { x: L - 14, y: y + 5, "text-anchor": "end", class: r && r.cv[metric] === best ? "b" : "", text: MODEL[m].name }),
        s("line", { x1: L, x2: R, y1: y, y2: y, stroke: GRID, "stroke-width": 8, "stroke-linecap": "round" }));
      if (r) {
        const line = s("line", { x1: L, x2: L, y1: y, y2: y, stroke: c, "stroke-width": 8, "stroke-linecap": "round" }), dots = r.folds[metric].map(() => s("circle", { cx: L, cy: y, r: 4, fill: "#fff", stroke: c, "stroke-width": 2 }));
        const mean = s("circle", { cx: L, cy: y, r: 9, fill: c, stroke: "#fff", "stroke-width": 2 }), val = s("text", { x: R + 12, y: y + 5, class: "num" + (r.cv[metric] === best ? " b" : ""), text: f3(r.cv[metric]) });
        g.append(line, ...dots, mean, val);
        const put = p => { const e = ease(p), v = r.cv[metric]; line.setAttribute("x2", L + (x(v) - L) * e); mean.setAttribute("cx", L + (x(v) - L) * e); dots.forEach((q, k) => q.setAttribute("cx", L + (x(r.folds[metric][k]) - L) * e)); };
        if (seen[m]) put(1); else { seen[m] = true; animate("lane" + m, 900, put); }
      } else if (now && now.model === m) g.append(s("text", { x: L + 14, y: y - 9, class: "ax", text: "training" }), s("circle", { cy: y, r: 6, fill: c }, s("animate", { attributeName: "cx", values: `${L};${R};${L}`, dur: "2.4s", repeatCount: "indefinite" })));
      pic.append(g);
    });
    box.replaceChildren(head, pic);
  };
  el.play = async () => el.update(models, now);
  return el;
};

/* ----------------------------------------------------------------------------------------- choose */
Stage.choose = ({ data: d, state, onAnswer }) => {
  const top = d.ranking[0], close = d.ranking.filter(r => r.f1 >= top.f1 - top.std).length, box = room("Average F1 of each model, and how much it varies"), act = h("div", { class: "verdict" });
  const who = m => MODEL[m] ? MODEL[m].name : m;
  const el = shell("Choose one, with a person", [
    h("p", { text: `${who(d.best)} has the best average. ${close > 1 ? `But ${close} models are within its own variation, so with other patients another one could come first.` : "Its lead is larger than its own variation."}` }),
    h("p", { text: "The computer only recommends. A model is used after someone approves it, and MLflow keeps every version." }),
  ], box, h("section", { class: "room" }, h("div", { class: "versus" },
    h("div", {}, h("h3", { text: "Approved until now" }), d.champion ? [h("p", { class: "answer", text: who(d.champion.algorithm) }), h("p", { text: `F1 ${f3(d.champion.cv_f1)}, version ${d.champion.version}` })] : h("p", { class: "quiet", text: "No model yet for this dataset." })),
    h("div", { class: "new" }, h("h3", { text: "New model" }), h("p", { class: "answer", text: who(d.best) }), h("p", { text: `F1 ${f3(d.best_f1)}${d.version ? `, version ${d.version}` : ""}` }))), act));
  el.answer = st => {
    if (st.answered == null) act.replaceChildren(h("div", {}, h("p", { class: d.advice.promote ? "good" : "no", text: d.advice.promote ? "Recommended: approve" : "Recommended: keep the current one" }), h("p", { class: "quiet", text: d.advice.reason })),
      h("div", { class: "row" }, h("button", { type: "button", class: "btn", onclick: () => onAnswer(false), text: "Reject" }), h("button", { type: "button", class: "btn main", onclick: () => onAnswer(true), text: "Approve" })));
    else act.replaceChildren(h("div", {}, h("p", { class: st.answered ? "good" : "no", text: st.answered ? "Approved" : "Rejected" }), h("p", { class: "quiet", text: st.replay ? "This is a replay, so nothing was saved." : !d.version ? "MLflow is not running, so the decision was not saved." : st.answered ? `Version ${d.version} is now the approved model in MLflow.` : `The approved model does not change. MLflow marks version ${d.version} as rejected.` })));
  };
  el.play = async () => {
    const W = widthOf(box, 420), L = 176, R = W - 62, lo = Math.max(0, Math.floor((Math.min(...d.ranking.map(r => r.f1 - r.std)) - .02) * 20) / 20), hi = Math.min(1, Math.ceil((Math.max(...d.ranking.map(r => r.f1 + r.std)) + .01) * 20) / 20), x = v => L + (Math.min(hi, v) - lo) / (hi - lo) * (R - L), lane = 34, H = d.ranking.length * lane + 28;
    const ticks = []; for (let t = lo; t <= hi + 1e-6; t += hi - lo > .3 ? .1 : .05) ticks.push(t);
    box.append(svg(W, H, "Ranking of the models", s("rect", { x: x(top.f1 - top.std), y: 0, width: x(top.f1) - x(top.f1 - top.std), height: H - 26, fill: "#fff3c4" }, s("title", { text: "Within the variation of the best model" })), ...ticks.map(t => [s("line", { x1: x(t), x2: x(t), y1: 0, y2: H - 26, stroke: GRID }), s("text", { x: x(t), y: H - 7, "text-anchor": "middle", class: "ax", text: t.toFixed(2) })]),
      ...d.ranking.map((r, i) => { const y = i * lane + 18, c = MODEL[r.model].c; return s("g", { ...hover(`${who(r.model)}\nF1 ${f3(r.f1)} ± ${f3(r.std)}`), style: `animation: arrive .5s ${i * 90}ms backwards` }, s("rect", { x: 0, y: y - 16, width: W, height: lane - 2, fill: "transparent" }),
        s("text", { x: L - 14, y: y + 5, "text-anchor": "end", class: i ? "" : "b", text: who(r.model) }), s("line", { x1: x(r.f1 - r.std), x2: x(r.f1 + r.std), y1: y, y2: y, stroke: c, "stroke-width": 3, "stroke-linecap": "round" }), s("circle", { cx: x(r.f1), cy: y, r: i ? 6 : 9, fill: c, stroke: "#fff", "stroke-width": 2 }), s("text", { x: R + 12, y: y + 5, class: i ? "" : "b", text: f3(r.f1) })); })),
      h("p", { class: "legend" }, h("span", {}, h("i", { style: "background:#fff3c4;border:1px solid #e0cf8a" }), "as good as the best one, within its variation")));
    el.answer(state);
  };
  return el;
};

/* ---------------------------------------------------------------------------------------- explain */
Stage.explain = ({ data: d, info }) => {
  const box = room("Average push on the risk, in points"), detail = h("section", { class: "room" });
  const el = shell("Explain the model", [
    h("p", { text: `What does ${MODEL[d.model].name} look at? We measured how far each measurement moves the risk for ${d.patients} patients it had not seen (Shapley values).` }),
    h("p", { text: "Click a measurement to see its effect on every one of these patients." }),
    h("p", { class: "quiet", text: "This shows what the model uses. It does not prove what causes the disease." }),
  ], h("div", { class: "two" }, box, detail));
  const pick = f => {
    box.querySelectorAll("[data-f]").forEach(g => g.setAttribute("aria-pressed", String(g.dataset.f === f.name)));
    detail.replaceChildren(h("h3", { text: f.label }));
    const W = widthOf(detail), H = 330, L = 52, B = 44, xs = f.points.map(p => p[0]), ys = f.points.map(p => 100 * p[1]), cat = f.kind !== "number" || new Set(xs).size < 6;
    const vals = [...new Set(xs)].sort((a, b) => a - b), top = Math.max(2, ...ys.map(Math.abs)) * 1.12, y = v => (H - B) / 2 - v / top * ((H - B) / 2 - 6);
    const lo = Math.min(...xs), hi = Math.max(...xs), x = v => cat ? L + (vals.indexOf(v) + .5) / vals.length * (W - L - 8) : L + 8 + (v - lo) / (hi - lo || 1) * (W - L - 24), rnd = seeded(5), t = top > 20 ? 20 : top > 8 ? 5 : 2;
    const tick = []; for (let v = -Math.floor(top / t) * t; v <= top; v += t) tick.push(v);
    const nm = v => f.kind === "number" ? nice(v) : f.option_labels[v];
    detail.append(svg(W, H, `Effect of ${f.label} on the risk`, ...tick.map(v => [s("line", { x1: L, x2: W, y1: y(v), y2: y(v), stroke: v ? GRID : INK2, "stroke-width": v ? 1 : 1.5 }), s("text", { x: L - 8, y: y(v) + 4, "text-anchor": "end", class: "ax", text: v > 0 ? "+" + v : v < 0 ? "\u2212" + -v : 0 })]),
      ...(cat ? vals : [lo, (lo + hi) / 2, hi]).map(v => s("text", { x: x(v), y: H - 24, "text-anchor": cat ? "middle" : v === lo ? "start" : v === hi ? "end" : "middle", class: "ax", text: nm(v) })), s("text", { x: (L + W) / 2, y: H - 5, "text-anchor": "middle", class: "ax", text: f.kind === "number" ? "measured value" : "answer" }),
      ...f.points.map(([v, p], i) => s("circle", { cx: x(v) + (cat ? (rnd() - .5) * Math.min(60, W / vals.length * .5) : 0), cy: y(100 * p), r: 5, fill: ACCENT, "fill-opacity": .75, stroke: "#fff", "stroke-width": 1.5, ...hover(`${f.label}: ${nm(v)}\n${p >= 0 ? "+" : ""}${(100 * p).toFixed(1)} points of risk`) }))),
      h("p", { class: "quiet", text: `Above the line, the measurement pushes the risk of "${info.sick}" up. Below, it pushes it down.` }));
  };
  el.play = async () => {
    const W = widthOf(box), lane = 34, L = Math.min(200, W * .46), max = d.features[0].mean_impact, R = W - 52, bars = [];
    box.append(svg(W, d.features.length * lane, "Most important measurements", ...d.features.map((f, i) => {
      const y = i * lane, bar = s("rect", { x: L, y: y + 9, width: 0, height: 16, rx: 4, fill: ACCENT }), val = s("text", { x: L + 8, y: y + 22, text: (100 * f.mean_impact).toFixed(1) }); bars.push([bar, val, f]);
      return s("g", { "data-f": f.name, role: "button", tabindex: 0, style: "cursor:pointer", onclick: () => pick(f), onkeydown: e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(f); } } }, s("rect", { x: 0, y: y + 1, width: W, height: lane - 2, class: "hit", fill: "transparent" }), s("text", { x: L - 10, y: y + 22, "text-anchor": "end", text: clip(f.label, L - 10) }), bar, val);
    })));
    pick(d.features[0]);
    await animate("stage", 1100, p => bars.forEach(([b, t, f], i) => { const w = Math.max(2, (R - L) * f.mean_impact / max * ease(part(p, i * .05, .5 + i * .05))); b.setAttribute("width", w); t.setAttribute("x", L + w + 8); }));
  };
  return el;
};
