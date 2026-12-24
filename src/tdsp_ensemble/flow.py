"""One live run, step by step: clean, check, split, train (8 models), choose, explain.

n8n (workflow 04) calls the steps one after the other; every step publishes events that the site shows as they
happen. If n8n is not reachable, or does not start, the same steps run directly in Python, so a demonstration
never stays stuck. Same code and same protocol as the main experiments: the scores are the real ones.

The step "choose" stops and waits for a person: the new model replaces the approved one only after a click.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import traceback
import urllib.parse
import urllib.request
import uuid
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from . import bundles, decision, tracking
from .config import FLOW_DIR, RUNS_DIR
from .datasets import SKIN1_MALIGNANT, SPECS, DatasetSpec, get_spec, load_prepared, load_raw
from .labels import COMMON, OUTCOMES, label
from .protocol import METRICS, N_FOLDS, SEED, compute_metrics, get_models, split_data
from .train import train_model, tuned_threshold

N8N_URL = os.environ.get("N8N_URL", "http://localhost:5678").rstrip("/")
N8N_WEBHOOK = "/webhook/tdsp-live"
APPROVAL_TIMEOUT = 1800
MODELS = list(get_models())
IDENTIFIERS = {"id", "Unnamed: 0", "lesion_id", "image_id"}
RENAMED = {"chest pain type": "cp", "resting ecg": "restecg", "sex": "sex_male", "localization": "loc", "Mode_Presentation": "presentation"}

RUNS: dict[str, "Run"] = {}


class FlowError(Exception):
    """The step cannot run now (unknown run, wrong order, run already driven by someone else)."""


class Run:
    def __init__(self, spec: DatasetSpec):
        self.id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        self.spec, self.driver = spec, "n8n"
        self.t0, self.last = time.time(), time.time()
        self.events: list[dict] = []
        self.data: dict = {}
        self.status = "running"                       # running, waiting (for approval), done, failed
        self.lock, self.step_lock = threading.Lock(), threading.Lock()
        self.outputs: dict = {}                       # answer of every finished step
        self.answered = threading.Event()
        self.approved: bool | None = None
        self.resume_url: str | None = None

    def emit(self, type_: str, **data) -> None:
        with self.lock:
            e = {"seq": len(self.events), "t": round(time.time() - self.t0, 2), "type": type_, **data}
            self.events.append(e)
            self.last = time.time()
        with open(FLOW_DIR / f"{self.id}.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(e) + "\n")

    @property
    def active(self) -> bool:
        return self.status == "running" and time.time() - self.last < 900


def get(run_id: str) -> Run:
    if run_id not in RUNS:
        raise FlowError(f"unknown run {run_id!r}")
    return RUNS[run_id]


# ------------------------------------------------------------------------------------------ the steps
RULE_KINDS = [("duplicates", ("duplicate", "extra images")), ("leak", ("leak", "post-diagnosis")), ("missing", ("nan",)),
              ("label", ("target",)), ("text", ("labels",)), ("column", ("dropped",))]


def _kind(text: str) -> str:
    low = text.lower()
    return next((k for k, words in RULE_KINDS if any(w in low for w in words)), "other")


def _clean(run: Run) -> dict:
    raw = load_raw(run.spec)
    X, y, log = load_prepared(run.spec)
    run.data.update(raw=raw, X=X, y=y)
    feats = decision.describe_features(X)
    missing = []
    for f in feats:
        after = float(X[f["columns"][0]].isna().mean())
        source = next((c for c in raw.columns if c == f["name"] or RENAMED.get(c) == f["name"]), None)
        before = float(raw[source].isna().mean()) if source else 0.0
        if after > 0:
            missing.append({"name": label(f["name"]), "before": round(100 * before, 1), "after": round(100 * after, 1)})
    return {"raw_rows": len(raw), "raw_columns": raw.shape[1] - 1, "rows": len(X), "removed": len(raw) - len(X), "features": len(feats),
            "columns": X.shape[1], "missing_cells": int(sum(X[f["columns"][0]].isna().sum() for f in feats)),
            "missing": sorted(missing, key=lambda m: -m["after"])[:8], "sick": int(y.sum()), "healthy": int((y == 0).sum()),
            "rules": [{"kind": _kind(t), "text": t} for t in log]}


def _alone(col: pd.Series, y: pd.Series) -> float:
    """How well one column alone predicts the answer (ROC-AUC): by its value, or by the fact that it is empty."""
    best = 0.5
    if 0 < col.isna().mean() < 1:
        best = roc_auc_score(y, col.isna())
        best = max(best, 1 - best)
    k = col.notna()
    if y[k].nunique() == 2:
        v = col[k]
        if not pd.api.types.is_numeric_dtype(v):
            v = v.map(y[k].groupby(v).mean()) if v.nunique() <= 20 else None
        if v is not None:
            a = roc_auc_score(y[k], v)
            best = max(best, a, 1 - a)
    return round(float(best), 3)


def _raw_answer(spec: DatasetSpec, raw: pd.DataFrame) -> pd.Series:
    t = raw[spec.target]
    if spec.code == "skin1":
        return t.isin(SKIN1_MALIGNANT).astype(int)
    return (t.astype(str).str.strip().str.lower().isin({"1", "y"})).astype(int)


def _check(run: Run) -> dict:
    from .validate import leakage_audit
    raw, X, y, spec = run.data["raw"], run.data["X"], run.data["y"], run.spec
    used = set(X.columns) | {f["name"] for f in decision.describe_features(X)}
    columns, answer = [], _raw_answer(spec, raw)
    for c in raw.columns:
        if c == spec.target:
            continue
        if c in used or RENAMED.get(c) in used:
            columns.append({"name": label(c), "raw": c, "status": "kept", "alone": _alone(raw[c], answer)})
        elif c in IDENTIFIERS:
            columns.append({"name": c, "raw": c, "status": "rejected", "why": "identifier"})
        else:
            columns.append({"name": COMMON.get(c.lower(), c.replace("_", " ")), "raw": c, "status": "rejected", "why": "leak", "alone": _alone(raw[c], answer)})
    reviewed = [{"name": label(k), "why": v} for k, v in spec.reviewed.items()]
    flags = [f for f in leakage_audit(X, y) if f["feature"] not in spec.reviewed]
    return {"columns": columns, "reviewed": reviewed, "open_flags": len(flags), "notes": spec.notes}


def _split(run: Run) -> dict:
    X_tr, X_te, y_tr, y_te = split_data(run.data["X"], run.data["y"])
    run.data.update(X_tr=X_tr, X_te=X_te, y_tr=y_tr, y_te=y_te, results={}, models={})
    return {"train": {"sick": int(y_tr.sum()), "healthy": int((y_tr == 0).sum())},
            "test": {"sick": int(y_te.sum()), "healthy": int((y_te == 0).sum())}, "folds": N_FOLDS}


def _train(run: Run, model: str) -> dict:
    d = run.data
    family, est, grid = get_models()[model]
    run.emit("model_started", model=model, settings=int(np.prod([len(v) for v in grid.values()])))
    t0 = time.time()
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    best, params, test, folds = train_model(est, grid, d["X_tr"], d["X_te"], d["y_tr"], d["y_te"], cv)
    d["models"][model] = best
    d["results"][model] = {"model": model, "family": "Reference" if family == "Référence" else family, "params": params,
                           "test": {k: round(float(v), 4) for k, v in test.items()},
                           "folds": {m: [round(float(v), 4) for v in folds[m]] for m in METRICS},
                           "cv": {m: float(np.mean(folds[m])) for m in METRICS},
                           "std": {m: float(np.std(folds[m])) for m in METRICS}, "seconds": round(time.time() - t0, 1)}
    run.emit("model_done", **d["results"][model])
    return {k: d["results"][model][k] for k in ("model", "seconds")} | {"cv_f1": round(d["results"][model]["cv"]["f1"], 4)}


def _choose(run: Run) -> dict:
    d = run.data
    res = d["results"]
    if set(res) != set(MODELS):
        raise FlowError(f"train the 8 models first ({len(res)} done)")
    ranking = sorted(res.values(), key=lambda r: -r["cv"]["f1"])
    best = ranking[0]["model"]
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    thr = tuned_threshold(d["models"][best], d["X_tr"], d["y_tr"], cv)
    bundles.save(run.spec.dataset_id, d["models"], d["X_tr"], d["X_te"], d["y_tr"], d["y_te"], best=best, threshold=thr,
                 cv_f1={m: r["cv"]["f1"] for m, r in res.items()})
    champion = tracking.champion(run.spec.dataset_id)
    table = pd.DataFrame([{"model": r["model"], "best_params": json.dumps(r["params"], default=str), "fit_time_s": r["seconds"],
                           **{f"test_{k}": v for k, v in r["test"].items()}, **{f"cv_{m}_mean": r["cv"][m] for m in METRICS},
                           **{f"cv_{m}_std": r["std"][m] for m in METRICS}} for r in res.values()])
    summary = {"dataset_id": run.spec.dataset_id, "imputation": "median", "n_rows": len(d["X"]), "n_features": d["X"].shape[1],
               "positive_rate": float(d["y"].mean()), "best_model_cv_f1": best, "best_cv_f1": ranking[0]["cv"]["f1"],
               "threshold": {"tuned_threshold": thr}}
    logged = tracking.log_dataset_run(table, summary, d["models"][best], d["X_tr"])
    d["version"] = (logged or {}).get("version")
    f1 = ranking[0]["cv"]["f1"]
    return {"best": best, "best_f1": round(f1, 4), "threshold": round(thr, 3), "version": d["version"], "champion": champion,
            "advice": tracking.recommend(f1, champion["cv_f1"] if champion else None),
            "ranking": [{"model": r["model"], "f1": round(r["cv"]["f1"], 4), "std": round(r["std"]["f1"], 4)} for r in ranking]}


def _explain(run: Run) -> dict:
    d = run.data
    best = max(d["results"].values(), key=lambda r: r["cv"]["f1"])["model"]
    out = decision.importance(decision.fast(d["models"][best]), d["X_tr"], d["X_te"])
    names = {f["name"]: f for f in _features(run.spec, d["X_tr"], d["X_te"])}
    for f in out["features"]:
        meta = names[f["name"]]
        f.update(label=meta["label"], kind=meta["kind"], option_labels=meta.get("option_labels"))
    return {"model": best, **out}


STEPS = {"clean": _clean, "check": _check, "split": _split, "choose": _choose, "explain": _explain}
NEEDS = {"check": "X", "split": "X", "train": "X_tr", "choose": "results", "explain": "results"}


def step(run_id: str, name: str, model: str | None = None, caller: str = "n8n") -> dict:
    run = get(run_id)
    with run.step_lock:                               # one step at a time; a repeated call gets the first answer
        if caller != run.driver:
            raise FlowError(f"run {run_id} is driven by {run.driver}")
        if (name, model) not in run.outputs:
            run.outputs[name, model] = _do(run, name, model)
        return run.outputs[name, model]


def _do(run: Run, name: str, model: str | None) -> dict:
    if NEEDS.get(name) and NEEDS[name] not in run.data:
        raise FlowError(f"step {name!r} called too early")
    try:
        if name == "train":
            if model not in MODELS:
                raise FlowError(f"unknown model {model!r}")
            return _train(run, model)
        run.emit("step_started", step=name)
        out = STEPS[name](run)
        run.emit("step_done", step=name, data=out)
        if name == "choose":
            run.status = "waiting"
        if name == "explain":
            run.status = "done"
            run.emit("run_done", seconds=round(time.time() - run.t0, 1))
        return out
    except FlowError:
        raise
    except Exception as e:
        run.status = "failed"
        run.emit("run_failed", step=name, message=f"{type(e).__name__}: {e}")
        traceback.print_exc()
        raise


# --------------------------------------------------------------------------------- human decision
def wait_for_approval(run_id: str, resume_url: str) -> dict:
    """Called by n8n before its Wait node: remembers where to send the answer of the person."""
    run = get(run_id)
    p = urllib.parse.urlsplit(resume_url)
    if not p.path.startswith("/webhook-waiting/"):
        raise FlowError("not an n8n resume URL")
    run.resume_url = N8N_URL + p.path + (f"?{p.query}" if p.query else "")   # n8n as seen from this process
    if run.approved is not None:                                               # the click came first
        threading.Thread(target=_resume, args=(run,), daemon=True).start()
    return {"waiting_for": "a click on Approve or Reject on the site"}


def _resume(run: Run) -> None:
    body = json.dumps({"approved": run.approved}).encode()
    for _ in range(20):                               # the Wait node may still be starting
        time.sleep(0.5)
        try:
            req = urllib.request.Request(run.resume_url, data=body, headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=10)
            return
        except OSError as e:
            err = e
    warnings.warn(f"n8n could not be resumed: {err}; the run continues without it")
    run.driver = "python"
    step(run.id, "explain", caller="python")


def answer(run_id: str, approved: bool) -> dict:
    """The click on the site."""
    run = get(run_id)
    if run.status != "waiting" or run.approved is not None:
        raise FlowError("this run is not waiting for a decision")
    run.approved = approved
    if run.data.get("version"):
        try:
            tracking.decide(run.spec.dataset_id, run.data["version"], approved)
        except Exception as e:  # noqa: BLE001
            warnings.warn(f"decision not saved in MLflow: {e}")
    run.status = "running"
    run.emit("decision", approved=approved, version=run.data.get("version"))
    run.answered.set()
    if run.driver == "n8n" and run.resume_url:
        threading.Thread(target=_resume, args=(run,), daemon=True).start()
    return {"approved": approved}


# --------------------------------------------------------------------------------------- start a run
def _drive(run: Run) -> None:
    """The same sequence as the n8n workflow, without n8n."""
    try:
        for name in ("clean", "check", "split"):
            step(run.id, name, caller="python")
        for m in MODELS:
            step(run.id, "train", m, caller="python")
        step(run.id, "choose", caller="python")
        if not run.answered.wait(APPROVAL_TIMEOUT):
            run.status = "failed"
            run.emit("run_failed", step="choose", message="Nobody approved or rejected the model within 30 minutes.")
            return
        step(run.id, "explain", caller="python")
    except Exception:  # noqa: BLE001  (already published as run_failed)
        pass


def _watch_n8n(run: Run, seconds: float = 15) -> None:
    time.sleep(seconds)
    if len(run.events) <= 1 and run.driver == "n8n":
        run.driver = "python"
        run.emit("driver", driver="python", message="n8n did not start the workflow, so Python runs the steps itself.")
        _drive(run)


def _call_n8n(run: Run) -> bool:
    body = json.dumps({"run_id": run.id, "dataset": run.spec.dataset_id}).encode()
    req = urllib.request.Request(N8N_URL + N8N_WEBHOOK, data=body, headers={"Content-Type": "application/json"})
    try:
        return urllib.request.urlopen(req, timeout=5).status == 200
    except OSError:
        return False


def dataset_info(spec: DatasetSpec) -> dict:
    p = RUNS_DIR / f"{spec.dataset_id}__median__summary.json"
    s = json.loads(p.read_text()) if p.exists() else {}
    yes, no = OUTCOMES[spec.code]
    return {"id": spec.dataset_id, "code": spec.code, "disease": spec.disease, "name": spec.name, "article_id": spec.article_id,
            "sick": yes, "healthy": no, "rows": s.get("n_rows"), "seconds": s.get("duration_s"), "best": s.get("best_model_cv_f1"),
            "best_f1": s.get("best_cv_f1"), "ready": bundles.path(spec.dataset_id).exists()}


def start(dataset: str, driver: str = "auto") -> Run:
    busy = next((r for r in RUNS.values() if r.active), None)
    if busy:
        raise FlowError(f"busy:{busy.id}")
    run = Run(get_spec(dataset))
    RUNS[run.id] = run
    for old in list(RUNS)[:-5]:
        del RUNS[old]
    use_n8n = driver == "auto" and _call_n8n(run)
    run.driver = "n8n" if use_n8n else "python"
    run.emit("run_started", dataset=dataset_info(run.spec), driver=run.driver, models=MODELS)
    threading.Thread(target=_watch_n8n if use_n8n else _drive, args=(run,), daemon=True).start()
    return run


# ---------------------------------------------------------------------------- the "decide" step of the site
def _features(spec, X_tr, X_te):
    from .labels import decorate
    return decorate(spec.code, decision.describe_features(pd.concat([X_tr, X_te])))


def _examples(p: np.ndarray, y: np.ndarray, thr: float) -> list[tuple[str, int]]:
    """Real test patients that show different situations."""
    out = []

    def pick(title, mask, score):
        idx = [i for i in np.flatnonzero(mask) if i not in {k for _, k in out}]
        if idx:
            out.append((title, int(idx[int(np.argmax(score[idx]))])))
    pick("High risk, sick", (y == 1), p)
    pick("Low risk, healthy", (y == 0), -p)
    pick("On the edge", np.abs(p - 0.5) <= 0.2, -np.abs(p - 0.5))
    pick("Sick, missed at 50%", (y == 1) & (p < 0.5), -np.abs(p - thr))
    pick("Healthy, false alarm", (y == 0) & (p >= 0.5), p)
    return out


def _map_axes(feats: list[dict], ranked: list[str]) -> list[str]:
    """The two axes of the 2D map: finely measured numbers first (a 0-3 score makes a poor axis), then the categories;
    inside each group, the most important measurement first."""
    def group(f):
        return (0 if f["levels"] >= 10 else 1) if f["kind"] == "number" else 2
    place = {n: i for i, n in enumerate(ranked)}
    return [f["name"] for f in sorted(feats, key=lambda f: (group(f), place.get(f["name"], len(ranked))))][:2]


def decide_setup(dataset: str) -> dict:
    spec = get_spec(dataset)
    b = bundles.load(spec.dataset_id)
    if "setup" not in b:
        for m in b["models"].values():
            decision.fast(m)
        feats = _features(spec, b["X_tr"], b["X_te"])
        best = b["models"][b["best"]]
        ranked = [f["name"] for f in decision.importance(best, b["X_tr"], b["X_te"], n_patients=25, top=40)["features"]]
        probs = {k: m.predict_proba(b["X_te"])[:, 1] for k, m in b["models"].items()}
        y = b["y_te"].to_numpy()
        patients = []
        for title, i in _examples(probs[b["best"]], y, b["threshold"]):
            patients.append({"title": title, "sick": bool(y[i]), "values": to_values(feats, b["X_te"].iloc[i])})
        axes = _map_axes(feats, ranked)
        shown = [to_values([f for f in feats if f["name"] in axes], r) for _, r in b["X_te"].iterrows()]
        b["setup"] = {"dataset": dataset_info(spec), "features": sorted(feats, key=lambda f: ranked.index(f["name"]) if f["name"] in ranked else 99),
                      "patients": patients, "models": list(b["models"]), "best": b["best"], "threshold": round(b["threshold"], 3),
                      "cv_f1": {k: round(v, 4) for k, v in b["cv_f1"].items()}, "axes": axes,
                      "test": {"y": y.tolist(), "p": {k: [round(float(v), 4) for v in p] for k, p in probs.items()},
                               "x": {n: [None if r[n] is None else round(r[n], 4) for r in shown] for n in axes}},
                      "notes": spec.notes}
    return b["setup"]


def to_values(feats: list[dict], row: pd.Series) -> dict:
    out = {}
    for f in feats:
        v = row[f["columns"]].to_numpy(dtype=float)
        out[f["name"]] = None if np.isnan(v).any() else (int(v.argmax()) if f["kind"] == "category" else float(v[0]))
    return out


def to_row(feats: list[dict], columns, values: dict) -> pd.DataFrame:
    row = dict.fromkeys(columns, np.nan)
    for f in feats:
        v = values.get(f["name"])
        if v is None:
            continue
        if f["kind"] == "category":
            for i, c in enumerate(f["columns"]):
                row[c] = float(i == int(v))
        else:
            row[f["columns"][0]] = float(v)
    return pd.DataFrame([row], columns=list(columns), dtype=float)


def decide(dataset: str, values: dict, model: str | None = None, why: bool = True) -> dict:
    setup = decide_setup(dataset)
    b = bundles.load(get_spec(dataset).dataset_id)
    model = model or b["best"]
    if model not in b["models"]:
        raise FlowError(f"unknown model {model!r}")
    row = to_row(setup["features"], b["X_tr"].columns, values)
    out = {"trace": decision.trace(b["models"][model], model, row),
           "risks": {k: round(float(m.predict_proba(row)[0, 1]), 4) for k, m in b["models"].items()}}
    if why:
        out["why"] = decision.reasons(b["models"][model], b["X_tr"], row, setup["features"])
    return out


def decide_map(dataset: str, values: dict, x: str, y: str) -> dict:
    setup = decide_setup(dataset)
    b = bundles.load(get_spec(dataset).dataset_id)
    feats = {f["name"]: f for f in setup["features"]}
    if x not in feats or y not in feats or x == y:
        raise FlowError("choose two different measurements")
    row = to_row(setup["features"], b["X_tr"].columns, values)
    return decision.risk_map(b["models"], row, feats[x], feats[y], pd.concat([b["X_tr"], b["X_te"]]))


def list_datasets() -> list[dict]:
    return [dataset_info(s) for s in SPECS]
