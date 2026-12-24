/* The run: receives events (live from n8n, or from a recording), walks through the rooms and draws the floor line. */
"use strict";
const STOPS = [["clean", "Clean"], ["check", "Check"], ["split", "Split"], ["train", "Train"], ["choose", "Choose"], ["explain", "Explain"], ["decide", "Decide"]];
const STAY = { clean: 9000, check: 9000, split: 6500, train: 3500 };                       // reading time of each room, in ms
const REPLAYS = window.TDSP_REPLAYS || {}, ONLINE = location.protocol.startsWith("http"), HERE = "http://" + (location.hostname || "localhost");
const WARDS = { heart: "Heart", diabetes: "Diabetes", kidney: "Kidney", liver: "Liver", skin: "Skin" };
const main = $("#main"), where = $("#where"), actions = $("#actions"), route = $("#route");
let server = null, datasets = [], picked = null, run = null;

async function api(path, body) {
  const r = await fetch(path, body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const out = await r.json().catch(() => ({}));
  if (!r.ok) throw Object.assign(new Error(typeof out.detail === "string" ? out.detail : `The server answered ${r.status}`), { status: r.status });
  return out;
}

/* -------------------------------------------------------------------------------------- floor line */
function drawRoute() {
  const W = Math.max(700, route.clientWidth), x = i => 70 + i / 6 * (W - 140), y = 34, reached = run ? run.reached : -1, now = run ? run.shown : -1, order = run ? run.order : Object.keys(MODEL);
  const pic = s("svg", { viewBox: `0 0 ${W} 96`, width: W, height: 96 }), done = run ? Math.max(0, reached) : 0;
  const seg = (a, b, on) => s("line", { x1: a, x2: b, y1: y, y2: y, stroke: on ? PATIENT : "#2b737b", "stroke-width": 6, "stroke-linecap": "round" });
  pic.append(seg(0, x(0), !!run), seg(x(0), x(1), done >= 1), seg(x(1), x(2), done >= 2), seg(x(4), x(5), done >= 5), seg(x(5), x(6), done >= 6), seg(x(6), W, false));
  order.forEach((m, i) => {                                                                // 8 models: 8 lines between Split and Choose
    const dy = y + (i - 3.5) * 7.4, a = x(2), b = x(3), c = x(4), k = (b - a) * .45, on = run && run.models[m], busy = run && run.running && run.running.model === m, win = run && run.data.choose && run.data.choose.best === m;
    pic.append(s("path", { d: `M${a} ${y}C${a + k} ${y} ${b - k * 1.3} ${dy} ${b - 14} ${dy}L${b + 14} ${dy}C${b + k * 1.3} ${dy} ${c - k} ${y} ${c} ${y}`, fill: "none", stroke: on || busy ? MODEL[m].c : "#2b737b", "stroke-width": win ? 6 : on ? 3.5 : 2, "stroke-dasharray": busy ? "5 5" : null, opacity: run && run.data.choose && !win ? .55 : 1 }));
  });
  STOPS.forEach(([k, t], i) => {
    const open = i <= reached && run, go = () => open && visit(i);
    const g = s("g", { class: `st${open ? " open" : ""}${i === now ? " now" : ""}`, role: open ? "button" : null, tabindex: open ? 0 : null, "aria-current": i === now ? "step" : null, "aria-label": t, onclick: go, onkeydown: e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); } } });
    if (i !== 3) g.append(s("circle", { class: "stop", cx: x(i), cy: y, r: i === now ? 13 : 10, fill: i === now ? PATIENT : open ? "#fff" : "#00474f", stroke: i === now ? "#fff" : open ? PATIENT : "#5f9aa0", "stroke-width": 4 }));
    else g.append(s("rect", { class: "stop", x: x(i) - 9, y: 1, width: 18, height: 66, rx: 9, fill: i === now ? PATIENT : open ? "#fff" : "#00474f", "fill-opacity": i === now || open ? 1 : .6, stroke: i === now ? "#fff" : open ? PATIENT : "#5f9aa0", "stroke-width": 3 }));
    g.append(s("text", { x: x(i), y: 87, text: t }), s("rect", { x: x(i) - 45, y: 0, width: 90, height: 94, fill: "transparent" })); pic.append(g);
  });
  route.replaceChildren(pic); if (now >= 0) route.scrollLeft = x(now) - route.clientWidth / 2;
}

/* ------------------------------------------------------------------------------------------- start */
function home() {
  if (run) { run.alive = false; if (run.stream) run.stream.close(); }
  run = null; actions.replaceChildren(); where.textContent = ""; document.title = "From raw data to a decision";
  const go = h("div", { class: "go" }), find = d => server && d.id in REPLAYS;
  const choose = d => { picked = d; main.querySelectorAll(".pick").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.id === d.id))); bar(); };
  const bar = () => {
    const d = picked, rec = REPLAYS[d.id];
    go.replaceChildren(h("div", {}, h("h3", { text: `${WARDS[d.disease]}: ${d.name}` }), h("p", { class: "quiet", text: `${d.rows ? int(d.rows) + " patients. " : ""}The models look for "${d.sick}".${server && d.seconds ? ` A live run takes about ${took(d.seconds)}.` : ""}` })),
      h("div", { class: "row" }, rec ? h("button", { type: "button", class: "btn" + (server ? "" : " main"), onclick: () => replay(d), text: "Play the recording" }) : null, server ? h("button", { type: "button", class: "btn main", onclick: e => { e.currentTarget.disabled = true; live(d, "auto"); }, text: "Start a live run" }) : null));
  };
  main.replaceChildren(h("div", { class: "start" },
    h("div", { class: "intro" }, h("h1", { text: "Follow the data, from the raw file to a decision about a patient" }),
      h("p", { text: "Choose a dataset. You will see it cleaned, checked and split, then 8 models trained on it, one approved, and each one deciding for a real patient." }),
      server ? null : h("p", { class: "note", text: ONLINE ? "The server did not answer, so only the recordings are available. Start Docker with \"docker compose up -d\" and reload this page to run it live." : "This page is open from the folder, so only the recordings are available. For a live run through n8n, start Docker and open localhost:8000." })),
    h("div", { class: "wards" }, Object.entries(WARDS).map(([k, t]) => h("section", { class: "ward" }, h("h3", { text: t }), datasets.filter(d => d.disease === k).map(d => h("button", { type: "button", class: "pick", "data-id": d.id, "aria-pressed": "false", disabled: !server && !(d.id in REPLAYS), onclick: () => choose(d) }, h("b", { text: d.name }), h("span", { text: `${d.rows ? int(d.rows) + " patients" : "not trained yet"}${find(d) ? ", recorded" : ""}` })))))), go));
  choose(picked || datasets.find(d => d.code === "heart3" && (server || d.id in REPLAYS)) || datasets.find(d => server || d.id in REPLAYS)); drawRoute();
}
const took = t => t < 50 ? `${Math.round(t / 10) * 10 || 10} seconds` : t < 100 ? "1 minute" : `${Math.round(t / 60)} minutes`;

/* --------------------------------------------------------------------------------------------- run */
function newRun(info, mode) {
  const r = { info, mode, alive: true, reached: -1, shown: -1, follow: true, paused: false, data: {}, models: {}, order: Object.keys(MODEL), running: null, answered: null, queue: [], log: [], driver: mode, id: null, wake: () => {}, skip: () => {} };
  run = r; picked = info; main.replaceChildren(h("p", { class: "quiet wait", text: mode === "replay" ? "Opening the recording" : "Calling n8n" })); controls(); drawRoute(); main.focus(); scrollTo(0, 0); return r;
}
function replay(d) {
  const r = newRun(REPLAYS[d.id].setup.dataset, "replay"); r.queue = [...REPLAYS[d.id].events]; pump(r);
}
async function live(d, driver) {
  const r = newRun(d, "live");
  try { r.id = (await api("/api/runs", { dataset: d.id, driver })).run_id; }
  catch (e) {
    const busy = /^busy:(.+)/.exec(e.message);
    if (!busy) return trouble(r, "The run did not start", e.message);
    main.replaceChildren(h("div", { class: "note" }, h("h3", { text: "Another run is still active" }), h("p", { text: "Only one run can train at a time, because it uses the whole computer." }), h("div", { class: "row", style: "margin-top:.7rem" }, h("button", { type: "button", class: "btn main", onclick: () => { const q = newRun(d, "live"); q.id = busy[1]; listen(q); }, text: "Watch that run" }), h("button", { type: "button", class: "btn", onclick: home, text: "Back to the datasets" }))));
    return;
  }
  listen(r);
}
function listen(r) {
  let last = -1; r.stream = new EventSource(`/api/runs/${r.id}/events`);
  r.stream.onmessage = m => { const e = JSON.parse(m.data); if (e.seq <= last) return; last = e.seq; r.queue.push(e); r.wake(); if (e.type === "run_done" || e.type === "run_failed") r.stream.close(); };
  r.stream.onerror = () => { if (r.alive && r.stream.readyState === 2 && !r.data.explain) trouble(r, "The connection to the run was lost", "Reload the page, then start again."); };
  pump(r);
}
function trouble(r, title, text) {
  if (r !== run) return; r.alive = false;
  main.replaceChildren(h("div", { class: "note" }, h("h3", { text: title }), h("p", { text }), h("div", { class: "row", style: "margin-top:.7rem" }, REPLAYS[r.info.id] ? h("button", { type: "button", class: "btn main", onclick: () => replay(r.info), text: "Play the recording" }) : null, h("button", { type: "button", class: "btn", onclick: home, text: "Back to the datasets" }))));
}

async function pump(r) {                                                                   // one event at a time, at a speed people can follow
  while (r.alive) {
    while (!r.queue.length && r.alive) await new Promise(ok => { r.wake = ok; });
    if (!r.alive) return; await handle(r, r.queue.shift());
  }
}
async function pause(r, ms) {                                                              // "Next" ends it, "Pause" and visits freeze it
  let skip = false, left = CALM ? Math.min(ms, 2500) : ms; r.skip = () => { skip = true; };
  while (r.alive && !skip && (left > 0 || r.paused || !r.follow)) { await new Promise(ok => setTimeout(ok, 100)); if (!r.paused && r.follow) left -= 100; }
  r.skip = () => {};
}
const reach = (r, i) => { r.reached = Math.max(r.reached, i); if (r.follow) open(r, i); else drawRoute(); };
const note = (r, text, e) => { r.log.push([e && e.t, text]); };

async function handle(r, e) {
  const by = r.driver === "python" ? "Python" : "n8n";
  if (e.type === "run_started") { r.driver = r.mode === "replay" ? "replay" : e.driver; r.order = e.models; r.info = e.dataset; note(r, r.mode === "replay" ? "Recording opened" : r.driver === "n8n" ? "n8n received the order to start" : "n8n did not answer, so Python starts the steps", e); controls(); }
  else if (e.type === "driver") { r.driver = e.driver; note(r, e.message, e); controls(); }
  else if (e.type === "step_started") {
    note(r, `${r.mode === "replay" ? "Step" : by + " started the step"} "${STOPS.find(k => k[0] === e.step)[1]}"`, e); if (r.reached < 0) main.replaceChildren(h("p", { class: "quiet wait", text: "Reading the raw file" }));
  } else if (e.type === "step_done") {
    r.data[e.step] = e.data; const i = STOPS.findIndex(k => k[0] === e.step); r.running = null; reach(r, i);
    if (STAY[e.step]) await pause(r, STAY[e.step]);
    if (e.step === "choose" && r.mode === "replay") while (r.alive && r.answered == null) await new Promise(ok => { r.wake = ok; });
    if (e.step === "explain") { r.reached = 6; controls(); drawRoute(); }
  } else if (e.type === "model_started") {
    r.running = e; note(r, `${r.mode === "replay" ? "Training" : by + " started"} ${MODEL[e.model].name}`, e); if (r.reached < 3) reach(r, 3); else trainChanged(r);
    if (r.mode === "replay") { const done = r.queue.find(q => q.type === "model_done"); await pause(r, Math.min(1700, 500 + 220 * done.seconds)); }
  } else if (e.type === "model_done") {
    r.models[e.model] = e; r.running = null; trainChanged(r); if (Object.keys(r.models).length === r.order.length) await pause(r, STAY.train);
  } else if (e.type === "decision") {
    if (r.mode !== "replay") { r.answered = e.approved; note(r, `A person ${e.approved ? "approved" : "rejected"} the model`, e); if (r.view && r.view.answer) r.view.answer(r); }
    await pause(r, 2600);
  } else if (e.type === "run_done") { note(r, `Finished in ${Math.round(e.seconds)} seconds`, e); controls(); }
  else if (e.type === "run_failed") trouble(r, `The step "${e.step}" stopped`, e.message);
  if (r === run) logChanged(r);
}
function trainChanged(r) { drawRoute(); controls(); if (r.view && r.view.update && r.shown === 3) r.view.update(r.models, r.running); }

/* ------------------------------------------------------------------------------------------- rooms */
function open(r, i) {
  const k = STOPS[i][0], d = r.data[k], info = r.info; r.shown = i;
  const view = k === "train" ? Stage.train({ models: r.models, order: r.order, running: r.running }) : k === "decide" ? Stage.decide({ info, source: sourceOf(r) }) : Stage[k]({ data: d, info, state: r, onAnswer: ok => decideRun(r, ok) });
  r.replay = r.mode === "replay"; r.view = view; tipOff(); main.replaceChildren(view); drawRoute(); controls();
  if (k !== "decide") { r.logBox = h("details", { class: "log" }, h("summary", { text: r.mode === "replay" ? "Log of the recorded run" : "What n8n did so far" }), h("ol", { style: "margin:.4rem 0 0;padding-left:1.3rem;font-size:.9rem" })); $(".say", view).append(r.logBox); logChanged(r); } else r.logBox = null;
  view.play();
}
function logChanged(r) { if (r.logBox) $("ol", r.logBox).replaceChildren(...r.log.map(([t, x]) => h("li", { text: t == null ? x : `${x} (${t.toFixed(1)} s)` }))); }
function visit(i) {
  const r = run; r.follow = i === r.reached || (i === 5 && r.reached === 6); open(r, i); scrollTo(0, 0);
}
function sourceOf(r) {
  const rec = REPLAYS[r.info.id];
  if (server && (r.mode === "live" || (datasets.find(d => d.id === r.info.id) || {}).ready)) {
    const id = r.info.id; return { edit: true, setup: r.setup, decide: (values, model) => api(`/api/decide/${id}`, { values, model }), map: values => api(`/api/decide/${id}/map`, { values, x: r.setup.axes[0], y: r.setup.axes[1] }) };
  }
  return { edit: false, setup: rec.setup, decide: async (v, m, i) => rec.decisions[i].models[m], map: async (v, i) => rec.decisions[i].map };
}
async function toDecide() {
  const r = run; r.reached = 6; r.follow = true;
  if (server && !r.setup) { main.replaceChildren(h("p", { class: "quiet wait", text: "Loading the patients" })); try { r.setup = await api(`/api/decide/${r.info.id}`); } catch (e) { if (!REPLAYS[r.info.id]) return trouble(r, "The models are not ready", e.message); datasets.find(d => d.id === r.info.id).ready = false; } }
  if (r === run) { open(r, 6); scrollTo(0, 0); }
}
async function decideRun(r, ok) {
  if (r.mode === "replay") { r.answered = ok; note(r, `You ${ok ? "approved" : "rejected"} the model`); r.view.answer(r); controls(); r.wake(); return; }
  try { await api(`/api/runs/${r.id}/decision`, { approved: ok }); } catch (e) { if (e.status !== 409) trouble(r, "The answer was not received", e.message); }
}

/* ---------------------------------------------------------------------------------------- controls */
function controls() {
  const r = run; if (!r) return;
  const i = r.shown, btn = (text, fn, cls = "btn") => h("button", { type: "button", class: cls, onclick: fn, text }), out = [], moving = i >= 0 && i < 4 && r.follow;
  if (!r.follow && r.reached < 6) out.push(btn("Back to the run", () => { r.follow = true; open(r, r.reached); }));
  if (moving && i !== 3) out.push(btn(r.paused ? "Continue" : "Pause", () => { r.paused = !r.paused; controls(); }), btn("Next", () => { r.paused = false; r.skip(); controls(); }));
  if (r.mode === "live" && r.driver === "n8n") out.push(h("a", { class: "btn", style: "text-decoration:none", href: `${HERE}:5678`, target: "_blank", rel: "noopener", text: "Open n8n" }));
  if (i === 5) out.push(btn("Decide for a patient", toDecide, "btn main"));
  out.push(btn("Change dataset", home)); actions.replaceChildren(...out);
  const n = Object.keys(r.models).length, step = i < 0 ? "starting" : i === 3 && r.running ? `training model ${n + 1} of ${r.order.length}` : i === 4 && r.answered == null ? "waiting for your answer" : STOPS[i][1].toLowerCase();
  where.textContent = `${WARDS[r.info.disease]}: ${r.info.name}, ${step}. ${r.mode === "replay" ? "Recording of a real run." : r.driver === "n8n" ? "Live, run by n8n." : r.driver === "python" ? "Live, run by Python because n8n did not answer." : ""}`;
}

addEventListener("resize", (() => { let t, w = innerWidth; return () => { clearTimeout(t); t = setTimeout(() => { if (innerWidth === w) return; w = innerWidth; drawRoute(); if (run && run.view && run.shown >= 0) { window.INSTANT = true; open(run, run.shown); setTimeout(() => { window.INSTANT = false; }, 400); } }, 200); }; })());
$("#home").addEventListener("click", home);
(async () => {
  if (ONLINE) try { server = await api("/api/datasets"); } catch { server = null; }
  datasets = server ? server.datasets : Object.values(REPLAYS).map(r => r.setup.dataset);
  if (server) $("#links").append(...[["n8n", ":5678"], ["MLflow", ":5000"], ["Report", "/report"]].map(([t, u]) => h("a", { href: u.startsWith(":") ? HERE + u : u, target: "_blank", rel: "noopener", text: t })));
  if (!datasets.length) { main.replaceChildren(h("div", { class: "note" }, h("h3", { text: "No recording found" }), h("p", { text: "Create one with: python -m tdsp_ensemble export-replay" }))); drawRoute(); return; }
  home();
})();
