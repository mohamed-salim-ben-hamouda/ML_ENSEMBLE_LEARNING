/* Small helpers shared by the pages: DOM, SVG, colours, tooltip, animation. No library, so the site works offline. */
"use strict";
const MODEL = {
  "DecisionTree (ref)": { name: "Decision tree", c: "#257de0" }, "LogisticRegression (ref)": { name: "Logistic regression", c: "#f47230" },
  "Bagging": { name: "Bagging", c: "#00b894" }, "RandomForest": { name: "Random forest", c: "#f2a600" },
  "GradientBoosting": { name: "Gradient boosting", c: "#ee7fac" }, "AdaBoost": { name: "AdaBoost", c: "#008a17" },
  "XGBoost": { name: "XGBoost", c: "#6a4ce2" }, "Stacking": { name: "Stacking", c: "#ec4647" },
};
const METRIC = { f1: "F1", recall: "Recall", precision: "Precision", roc_auc: "ROC AUC", accuracy: "Accuracy" };
const INK = "#0d2b33", INK2 = "#48626a", RULE = "#cddade", GRID = "#e4ecee", PATIENT = "#ffc81f", ACCENT = "#00737d";
const RAMP = [[238, 246, 246], [196, 224, 225], [138, 192, 195], [72, 152, 158], [18, 112, 120], [0, 77, 85], [0, 44, 50]];
const CALM = matchMedia("(prefers-reduced-motion: reduce)").matches;

const $ = (s, el = document) => el.querySelector(s);
function make(ns, tag, attrs, kids) {
  const el = ns ? document.createElementNS(ns, tag) : document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "text") el.textContent = v;
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const k of kids.flat(9)) if (k != null && k !== false) el.append(k);
  return el;
}
const h = (tag, attrs, ...kids) => make(null, tag, attrs, kids);
const s = (tag, attrs, ...kids) => make("http://www.w3.org/2000/svg", tag, attrs, kids);
const svg = (w, ht, label, ...kids) => s("svg", { viewBox: `0 0 ${w} ${ht}`, width: w, height: ht, role: "img", "aria-label": label }, ...kids);

const put = (el, ...kids) => el.replaceChildren(...kids.flat(9).filter(k => k != null && k !== false));

const pct = (v, d = 0) => `${(100 * v).toFixed(d)}%`;
const f3 = v => v.toFixed(3);
const int = v => Math.round(v).toLocaleString("en-US");
const nice = v => Math.abs(v) >= 1000 ? int(v) : String(+v.toFixed(Math.abs(v) >= 100 ? 0 : Math.abs(v) >= 10 ? 1 : 2));
const clip = (t, px) => t.length * 7.1 <= px ? t : t.slice(0, Math.max(3, Math.floor(px / 7.1) - 1)) + "\u2026";
const plural = (n, one, many = one + "s") => `${int(n)} ${n === 1 ? one : many}`;
function risk(v) {                                   // light = low risk, dark = high risk
  const x = Math.min(1, Math.max(0, v)) * (RAMP.length - 1), i = Math.min(RAMP.length - 2, Math.floor(x)), f = x - i;
  return RAMP[i].map((a, k) => Math.round(a + f * (RAMP[i + 1][k] - a)));
}
const riskCss = v => `rgb(${risk(v).join(",")})`;
const wait = ms => new Promise(r => setTimeout(r, CALM || window.INSTANT ? 0 : ms));

/* Runs draw(0..1) for ms milliseconds. A newer animation with the same key stops the older one. */
const running = {};
function animate(key, ms, draw) {
  const id = running[key] = (running[key] || 0) + 1;
  if (CALM || window.INSTANT || document.hidden) { draw(1); return Promise.resolve(true); }
  return new Promise(done => {
    const t0 = performance.now();
    const guard = setTimeout(() => { if (running[key] === id) { running[key]++; draw(1); } done(true); }, ms + 1500);   // tab in the background
    (function tick(now) {
      if (running[key] !== id) { clearTimeout(guard); return done(false); }
      const p = Math.min(1, Math.max(0, (now - t0) / ms));
      draw(p);
      if (p < 1) requestAnimationFrame(tick); else { clearTimeout(guard); done(true); }
    })(t0);
  });
}
const ease = p => 1 - Math.pow(1 - p, 3);
const part = (p, a, b) => Math.min(1, Math.max(0, (p - a) / (b - a)));

const tip = $("#tip");
function tipAt(e, text) {
  tip.textContent = text; tip.hidden = false;
  const r = tip.getBoundingClientRect(), x = e.clientX, y = e.clientY;
  tip.style.left = Math.max(6, Math.min(innerWidth - r.width - 6, x + 14)) + "px";
  tip.style.top = (y + r.height + 24 > innerHeight ? y - r.height - 12 : y + 18) + "px";
}
const tipOff = () => { tip.hidden = true; };
const hover = text => ({ onpointermove: e => tipAt(e, typeof text === "function" ? text(e) : text), onpointerleave: tipOff });

function canvas(w, ht, label) {
  const c = h("canvas", { role: "img", "aria-label": label }), k = Math.min(2, devicePixelRatio || 1);
  c.width = w * k; c.height = ht * k; c.style.width = w + "px"; c.style.height = ht + "px";
  const g = c.getContext("2d"); g.scale(k, k);
  return [c, g];
}
const room = (title, ...kids) => h("section", { class: "room" }, title && h("h3", { text: title }), ...kids);
const widthOf = (el, min = 300) => Math.max(min, Math.floor(el.clientWidth - 2 * parseFloat(getComputedStyle(el).paddingLeft || 0)));
const tabs = (items, current, pick) => h("div", { class: "tabs", role: "group" },
  Object.entries(items).map(([k, t]) => h("button", { type: "button", "aria-pressed": String(k === current), onclick: () => pick(k), text: t })));
const seeded = n => { let a = n * 7919 + 17; return () => ((a = (a * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff); };
