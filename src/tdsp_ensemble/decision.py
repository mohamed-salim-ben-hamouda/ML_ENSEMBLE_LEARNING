"""How each trained model reaches its decision for one patient, in a form the site can animate.

``trace`` opens the fitted model and returns its real intermediate results, never an approximation:
  tree      the questions on the path from the root to the leaf (and the tree around it)
  forest    the vote of every tree (Random Forest, Bagging)
  boosting  the risk after each added tree (Gradient Boosting, AdaBoost, XGBoost)
  linear    the push of every measurement before the S-curve (logistic regression)
  stacking  the opinion of the 5 base models and the weight each one gets
The last value of the animation is the probability the model really predicts (checked in tests/test_site.py).

``reasons`` / ``importance`` are Shapley values (SHAP, permutation method) in probability units, computed on the
original variables: the columns of a one-hot encoded variable move together, so no impossible patient is created.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

MAX_TREE_NODES = 63


# ---------------------------------------------------------------------------------------- features
def describe_features(X: pd.DataFrame) -> list[dict]:
    """Original variables behind the model columns: number, binary (0/1) or category (one-hot group)."""
    groups: dict[str, list[str]] = {}
    for c in X.columns:
        groups.setdefault(c.split("_")[0], []).append(c)
    out, done = [], set()
    for c in X.columns:
        if c in done:
            continue
        cols = groups[c.split("_")[0]]
        known = X[cols].dropna()
        if len(cols) > 1 and known.isin([0, 1]).all().all() and (known.sum(axis=1) == 1).all():
            name = c.split("_")[0]
            out.append({"name": name, "kind": "category", "columns": cols, "options": [k[len(name) + 1:] for k in cols],
                        "default": int(known.sum().to_numpy().argmax())})
            done.update(cols)
            continue
        v = X[c].dropna()
        if v.isin([0, 1]).all():
            out.append({"name": c, "kind": "binary", "columns": [c], "default": int(v.median() >= 0.5)})
        else:
            decimals = next((d for d in range(4) if np.allclose(v, v.round(d))), 4)
            step = float(10.0 ** -decimals)
            out.append({"name": c, "kind": "number", "columns": [c], "min": float(v.min()), "max": float(v.max()),
                        "step": step, "levels": int(v.nunique()), "default": float(v.median())})
        done.add(c)
    return out


def fast(model):
    """Single-patient predictions: starting parallel workers costs far more than the prediction itself."""
    clf = model.named_steps["clf"]
    if "n_jobs" in clf.get_params(deep=False):
        clf.set_params(n_jobs=1)
    return model


def _risk(model, X) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


# ------------------------------------------------------------------------------------------- traces
def _walk(tree, xs32) -> list[int]:
    left, right, feat, thr = tree.children_left, tree.children_right, tree.feature, tree.threshold
    path = [0]
    while left[path[-1]] != -1:
        n = path[-1]
        path.append(int(left[n] if xs32[feat[n]] <= thr[n] else right[n]))
    return path


def _node_risk(tree, n) -> float:
    v = tree.value[n][0]
    return float(v[1] / v.sum())


def _steps(tree, xs32, x, cols, mean, scale) -> list[dict]:
    path = _walk(tree, xs32)
    out = []
    for a, b in zip(path, path[1:]):
        j = int(tree.feature[a])
        out.append({"node": a, "column": cols[j], "threshold": float(tree.threshold[a] * scale[j] + mean[j]), "value": float(x[j]),
                    "yes": bool(b == tree.children_left[a]), "risk": _node_risk(tree, b), "patients": int(tree.n_node_samples[b])})
    return out


def _tree(clf, xs32, x, cols, mean, scale) -> dict:
    t = clf.tree_
    path = set(_walk(t, xs32))
    small = t.node_count <= MAX_TREE_NODES
    nodes, stack = [], [(0, None, None, 0)]
    while stack:
        n, parent, side, depth = stack.pop()
        leaf = t.children_left[n] == -1
        j = int(t.feature[n])
        opened = not leaf and (small or n in path)
        nodes.append({"id": n, "parent": parent, "side": side, "depth": depth, "leaf": bool(leaf), "opened": bool(opened),
                      "risk": _node_risk(t, n), "patients": int(t.n_node_samples[n]), "on_path": n in path,
                      **({} if leaf else {"column": cols[j], "threshold": float(t.threshold[n] * scale[j] + mean[j])})})
        if opened:
            stack += [(int(t.children_right[n]), n, "no", depth + 1), (int(t.children_left[n]), n, "yes", depth + 1)]
    steps = _steps(t, xs32, x, cols, mean, scale)
    return {"kind": "tree", "nodes": nodes, "path": steps, "start": _node_risk(t, 0),
            "end": steps[-1]["risk"] if steps else _node_risk(t, 0)}


def _forest(clf, xs32, x, cols, mean, scale) -> dict:
    X1 = xs32.reshape(1, -1)
    votes, trees = [], []
    for e in clf.estimators_:
        v = e.tree_.predict(X1)[0].ravel()
        votes.append(float(v[1] / v.sum()))
        trees.append([[s["column"], round(s["threshold"], 4), s["yes"]] for s in _steps(e.tree_, xs32, x, cols, mean, scale)]
                     if len(trees) < 60 else None)
    return {"kind": "forest", "votes": votes, "trees": [t for t in trees if t is not None], "end": float(np.mean(votes))}


def _xgb_series(clf, xs) -> list[float]:
    import xgboost as xgb
    b = clf.get_booster()
    base = json.loads(b.save_config())["learner"]["learner_model_param"]["base_score"]
    d = xgb.DMatrix(xs)
    return [float(str(base).strip("[]"))] + [float(b.predict(d, iteration_range=(0, i + 1))[0]) for i in range(b.num_boosted_rounds())]


def trace(model, name: str, row: pd.DataFrame) -> dict:
    """The decision of one fitted pipeline for one patient (``row``: one-row DataFrame, missing values allowed)."""
    cols = list(row.columns)
    x_imputed = np.asarray(model.named_steps["imputer"].transform(row), dtype=float)
    scaler, clf = model.named_steps["scaler"], model.named_steps["clf"]
    xs = scaler.transform(x_imputed)
    x, xs32, mean, scale = x_imputed[0], xs[0].astype(np.float32), scaler.mean_, scaler.scale_
    if name == "DecisionTree (ref)":
        out = _tree(clf, xs32, x, cols, mean, scale)
    elif name in ("RandomForest", "Bagging"):
        out = _forest(clf, xs32, x, cols, mean, scale)
    elif name == "GradientBoosting":
        s = [float(clf.init_.class_prior_[1])] + [float(p[0, 1]) for p in clf.staged_predict_proba(xs)]
        out = {"kind": "boosting", "series": s, "end": s[-1]}
    elif name == "AdaBoost":
        s = [0.5] + [float(p[0, 1]) for p in clf.staged_predict_proba(xs)]
        out = {"kind": "boosting", "series": s, "end": s[-1]}
    elif name == "XGBoost":
        s = _xgb_series(clf, xs)
        out = {"kind": "boosting", "series": s, "end": s[-1]}
    elif name == "LogisticRegression (ref)":
        push = clf.coef_[0] * xs[0]
        total = float(push.sum() + clf.intercept_[0])
        out = {"kind": "linear", "intercept": float(clf.intercept_[0]), "total": total, "end": float(1 / (1 + np.exp(-total))),
               "terms": [{"column": c, "value": float(v), "push": float(p)} for c, v, p in zip(cols, x, push)]}
    elif name == "Stacking":
        opinions, final = clf.transform(xs)[0], clf.final_estimator_
        total = float(final.coef_[0] @ opinions + final.intercept_[0])
        out = {"kind": "stacking", "intercept": float(final.intercept_[0]), "total": total, "end": float(1 / (1 + np.exp(-total))),
               "opinions": [{"model": m, "risk": float(o), "weight": float(w)}
                            for m, o, w in zip(clf.named_estimators_, opinions, final.coef_[0])]}
    else:
        raise KeyError(name)
    out["model"], out["probability"] = name, float(_risk(model, row)[0])
    return out


# ------------------------------------------------------------------------------------- 2D decision map
def _axis(f: dict, row: pd.DataFrame, X_ref: pd.DataFrame, n: int) -> tuple[np.ndarray, list[float]]:
    """Values of one axis and its limits: n steps for a number, one band per answer for a category."""
    if f["kind"] != "number":
        k = len(f["options"]) if f["kind"] == "category" else 2
        return np.arange(k, dtype=float), [-0.5, k - 0.5]
    c = f["columns"][0]
    lo, hi = X_ref[c].quantile([0.01, 0.99])
    v = row[c].iloc[0]
    if v == v:
        lo, hi = min(lo, v), max(hi, v)
    return np.linspace(lo, hi, n), [float(lo), float(hi)]


def risk_map(models: dict, row: pd.DataFrame, fx: dict, fy: dict, X_ref: pd.DataFrame, n: int = 34) -> dict:
    """Risk given by each model when two measurements change and the rest of the patient stays the same (0-100)."""
    (vx, rx), (vy, ry) = _axis(fx, row, X_ref, n), _axis(fy, row, X_ref, n)
    grid = pd.DataFrame(np.repeat(row.to_numpy(dtype=float), len(vx) * len(vy), axis=0), columns=row.columns)
    gy, gx = np.meshgrid(vy, vx, indexing="ij")
    for f, v in ((fx, gx.ravel()), (fy, gy.ravel())):
        if f["kind"] == "category":
            for i, c in enumerate(f["columns"]):
                grid[c] = (v == i).astype(float)
        else:
            grid[f["columns"][0]] = v
    return {"x": fx["name"], "y": fy["name"], "nx": len(vx), "ny": len(vy), "x_range": rx, "y_range": ry,
            "risk": {k: np.rint(100 * _risk(m, grid)).astype(int).tolist() for k, m in models.items()}}


# ------------------------------------------------------------------------------------ Shapley values
def _impute(model, X: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(model.named_steps["imputer"].transform(X), columns=X.columns)


def shapley(model, background: pd.DataFrame, X: pd.DataFrame, feats: list[dict], n_perm: int, seed: int = 42):
    """Shapley values by random orderings of the variables, each used forwards and backwards.

    Returns (base risk, matrix patients x variables). Rows add up exactly to risk - base."""
    rng = np.random.default_rng(seed)
    B, Z = background.to_numpy(dtype=float), X.to_numpy(dtype=float)
    idx = [[X.columns.get_loc(c) for c in f["columns"]] for f in feats]
    G, b = len(feats), len(B)
    phi = np.zeros((len(Z), G))
    orders = [o for _ in range(n_perm) for p in [rng.permutation(G)] for o in (p, p[::-1])]
    for i, z in enumerate(Z):
        blocks = []
        for order in orders:
            cur = B.copy()
            blocks.append(cur.copy())
            for g in order:
                cur[:, idx[g]] = z[idx[g]]
                blocks.append(cur.copy())
        p = _risk(model, pd.DataFrame(np.vstack(blocks), columns=X.columns)).reshape(len(orders), G + 1, b).mean(axis=2)
        for k, order in enumerate(orders):
            phi[i, order] += np.diff(p[k])
    return float(_risk(model, background).mean()), phi / len(orders)


def _background(model, X_tr, n):
    return _impute(model, X_tr.sample(min(n, len(X_tr)), random_state=42))


def reasons(model, X_tr: pd.DataFrame, row: pd.DataFrame, feats: list[dict] | None = None) -> dict:
    """Why this risk for this patient: impact of every variable, in probability points."""
    feats = feats or describe_features(X_tr)
    x = _impute(model, row)
    base, phi = shapley(model, _background(model, X_tr, 40), x, feats, n_perm=5)
    out = [{"name": f["name"], "impact": float(v)} for f, v in zip(feats, phi[0])]
    return {"base": base, "reasons": sorted(out, key=lambda r: -abs(r["impact"]))}


def importance(model, X_tr: pd.DataFrame, X_te: pd.DataFrame, n_patients: int = 60, top: int = 10) -> dict:
    """Which variables matter over many patients, with one point per patient for the detail graph."""
    feats = describe_features(pd.concat([X_tr, X_te]))
    X = _impute(model, X_te.sample(min(n_patients, len(X_te)), random_state=42))
    base, phi = shapley(model, _background(model, X_tr, 25), X, feats, n_perm=2)
    mean_abs = np.abs(phi).mean(axis=0)
    items = []
    for j in np.argsort(-mean_abs)[:top]:
        f = feats[j]
        v = X[f["columns"]].to_numpy(dtype=float)
        value = v.argmax(axis=1) if f["kind"] == "category" else v[:, 0]
        items.append({"name": f["name"], "mean_impact": float(mean_abs[j]),
                      "points": [[round(float(a), 4), round(float(p), 4)] for a, p in zip(value, phi[:, j])]})
    return {"base": base, "patients": len(X), "features": items}
