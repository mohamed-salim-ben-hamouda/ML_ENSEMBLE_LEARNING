"""Additions made after comparing our work with the two other projects of the team.

  explain_all     Shapley values of the best model of every dataset (idea: ensemble_tdsp_project)
  extra_checks    nested CV, SMOTE, Shapley and article tables for the report
  article_table   our accuracy next to the article's (idea: ensemble_tdsp_project)
  log_models      sends existing runs to MLflow without training again (idea: both projects)
"""
from __future__ import annotations

import json

import pandas as pd
from scipy import stats

from . import bundles, decision, tracking
from .config import RESULTS_DIR, RUNS_DIR
from .datasets import SPECS, get_spec
from .labels import label

# Mahajan et al. (2024), Table 3: best accuracy (%) among the 6 techniques we share (bagging, random forest, gradient
# boosting, AdaBoost, XGBoost, classical stacking)
ARTICLE_ACCURACY = {"D1": 95, "D2": 89, "D3": 99, "D4": 99, "D5": 82, "D6": 80, "D7": 100, "D8": 98, "D9": 77, "D10": 97,
                    "D11": 72, "D12": 100, "D13": 100, "D14": 100, "D15": 100, "D16": 96}
# why our score differs, only where we tested it (docs/project/article_comparison)
ARTICLE_NOTES = {"D3": "723 duplicate rows: 79 -> 96 when put back", "D4": "`time` removed: 75 -> 80 when put back, does not explain 99",
                 "D7": "leaking columns removed: 76 -> 100 when put back", "D8": "269 duplicate rows: 96 -> 99 when put back",
                 "D10": "632 duplicate rows: 83 -> 96 when put back", "D15": "different task: 2 classes here, 7 in the article",
                 "D16": "different task: 2 classes here, 6 in the article"}


def article_table(med: pd.DataFrame) -> pd.DataFrame:
    ens = med[~med.model.str.contains("ref")]
    t = pd.DataFrame({"article best accuracy (%)": ARTICLE_ACCURACY})
    t["our best accuracy (%)"] = (100 * ens.groupby("paper_id").test_accuracy.max()).round(1)
    t["difference"] = (t.iloc[:, 1] - t.iloc[:, 0]).round(1)
    t["checked explanation"] = pd.Series(ARTICLE_NOTES).reindex(t.index).fillna("")
    t.insert(0, "dataset", [s.dataset_id for s in SPECS])
    return t.dropna().set_index("dataset")


def extra_checks(med: pd.DataFrame) -> tuple[dict, dict]:
    """Summary and tables of the additions, from the files already computed in ``results/`` (missing ones are skipped)."""
    summary, tables = {}, {"article": article_table(med)}
    p = RESULTS_DIR / "nested_cv.csv"
    if p.exists():
        d = med[["dataset_id", "model", "cv_f1_mean"]].merge(pd.read_csv(p)[["dataset_id", "model", "nested_f1_mean"]])
        cv, nested = (d.pivot(index="dataset_id", columns="model", values=c) for c in ("cv_f1_mean", "nested_f1_mean"))
        rank = nested.rank(axis=1, ascending=False).mean()
        t = pd.DataFrame({"CV F1": cv.mean(), "nested CV F1": nested.mean(), "difference": (cv - nested).mean(),
                          "mean rank (CV)": cv.rank(axis=1, ascending=False).mean(), "mean rank (nested)": rank})
        tables["nested"] = t.sort_values("mean rank (nested)")
        summary["nested"] = {"mean_gap": float((cv - nested).stack().mean()), "best_model": rank.idxmin(), "best_rank": float(rank.min()),
                             "friedman_p": float(stats.friedmanchisquare(*[nested[c] for c in nested]).pvalue),
                             "same_best_model": int((cv.idxmax(axis=1) == nested.idxmax(axis=1)).sum()), "n_datasets": len(cv)}
    p = RESULTS_DIR / "smote_comparison.csv"
    if p.exists():
        d = pd.read_csv(p)
        cols = ["f1", "recall", "precision", "roc_auc", "auprc"]
        a, b = (d[d.smote == s].set_index(["dataset_id", "model"])[cols] for s in (False, True))
        change = (b - a).rename(columns=lambda c: f"{c} change")
        per = change.groupby("dataset_id").mean()
        per.insert(0, "minority is the disease", d.groupby("dataset_id").minority_is_disease.first())
        tables["smote_per_dataset"], tables["smote_per_model"] = per, change.groupby("model").mean()
        x = per["f1 change"]
        summary["smote"] = {"n_datasets": len(per), "datasets_f1_better": int((x > 0).sum()), **{f"mean_{c}_change": float(change[f"{c} change"].mean()) for c in cols},
                            "f1_wilcoxon_p": float(stats.wilcoxon(x).pvalue) if x.abs().sum() > 0 else 1.0}
    p = RESULTS_DIR / "explainability.csv"
    if p.exists():
        d = pd.read_csv(p)
        d["text"] = d.label + " (" + (100 * d.mean_impact).round(1).astype(str) + ")"
        t = d[d["rank"] <= 3].pivot(index="dataset_id", columns="rank", values="text").add_prefix("most important ")
        t.insert(0, "model", d.groupby("dataset_id").model.first())
        tables["explainability"] = t
    return summary, tables


def explain_all(datasets=None) -> pd.DataFrame:
    p = RESULTS_DIR / "explainability.csv"
    rows = [] if not datasets or not p.exists() else pd.read_csv(p).to_dict("records")
    ids = [get_spec(k).dataset_id for k in datasets] if datasets else [s.dataset_id for s in SPECS]
    rows = [r for r in rows if r["dataset_id"] not in ids]
    for ds in ids:
        b = bundles.load(ds)
        imp = decision.importance(decision.fast(b["models"][b["best"]]), b["X_tr"], b["X_te"], top=5)
        rows += [{"dataset_id": ds, "model": b["best"], "rank": i, "variable": f["name"], "label": label(f["name"]),
                  "mean_impact": round(f["mean_impact"], 4)} for i, f in enumerate(imp["features"], 1)]
        print(f"  {ds} ({b['best']}): " + ", ".join(label(f["name"]) for f in imp["features"][:3]), flush=True)
    df = pd.DataFrame(rows).sort_values(["dataset_id", "rank"])
    df.to_csv(p, index=False)
    return df


def log_models(datasets=None) -> None:
    if not tracking.available():
        raise SystemExit(f"MLflow is not reachable at {tracking.uri()}")
    ids = [get_spec(k).dataset_id for k in datasets] if datasets else [s.dataset_id for s in SPECS]
    for ds in ids:
        for imp in ("median", "ann"):
            f = RUNS_DIR / f"{ds}__{imp}.csv"
            if not f.exists():
                continue
            b = bundles.load(ds)
            s = json.loads((RUNS_DIR / f"{ds}__{imp}__summary.json").read_text())
            r = tracking.log_dataset_run(pd.read_csv(f), s, b["models"][b["best"]], b["X_tr"])
            if r is None:
                raise SystemExit(f"{ds} ({imp}) was not logged")
            print(f"  {ds} ({imp}) logged" + (f", version {r['version']}" if "version" in r else ""), flush=True)
