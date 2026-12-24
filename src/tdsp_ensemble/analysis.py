"""TDSP stage 4 - Evaluation / Customer Acceptance: cross-dataset analysis (n8n workflow 3).

Reads every run of ``outputs/runs`` and answers the research questions:
  RQ1  best technique across the 16 datasets: mean ranks, wins, Friedman test + Nemenyi critical difference,
       ensembles vs the reference models;
  RQ2  recall / precision balance, false negatives, effect of a recall-oriented decision threshold;
  RQ3  dataset characteristics (size, features, imbalance, missingness) vs performance (Spearman);
  RQ4  ANN vs median imputation: classification scores (paired Wilcoxon) and imputation error;
  plus the additions of ``extras.py``: nested CV, SMOTE, Shapley values, comparison with the article.
Writes ``results/all_results.csv``, ``results/summary.json``, ``docs/model/model_report.md`` and the HTML
report ``outputs/reports/report.html`` (figures embedded). Works on partial results (completed runs only).
"""
from __future__ import annotations

import base64
import io
import json
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from scipy import stats  # noqa: E402

from .config import DOCS_DIR, FIG_DIR, OUTPUTS, REPORT_DIR, RESULTS_DIR, RUNS_DIR  # noqa: E402
from .datasets import SPECS_BY_ID  # noqa: E402
from .protocol import METRICS, REFERENCE_MODELS  # noqa: E402

sns.set_theme(style="whitegrid")
MODEL_ORDER = ["DecisionTree (ref)", "LogisticRegression (ref)", "Bagging", "RandomForest", "GradientBoosting",
               "AdaBoost", "XGBoost", "Stacking"]
FAMILY_EN = {"Référence": "Reference"}
# Demsar (2006): critical values q_alpha (alpha = 0.05) of the Nemenyi test, by number of classifiers
Q_NEMENYI = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}


# ------------------------------------------------------------------------------------------- loading
def load_runs() -> tuple[pd.DataFrame, dict]:
    files = sorted(p for p in RUNS_DIR.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"no run found in {RUNS_DIR}: run workflow 2 (or `run-all`) first")
    df = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    df["family"] = df["family"].replace(FAMILY_EN)
    summaries = {}
    for p in RUNS_DIR.glob("*__summary.json"):
        s = json.loads(p.read_text())
        summaries[(s["dataset_id"], s["imputation"])] = s
    return df, summaries


def complete_block(df: pd.DataFrame) -> pd.DataFrame:
    """Datasets with all 8 models (needed for rank-based tests)."""
    n = df.groupby("dataset_id")["model"].nunique()
    return df[df.dataset_id.isin(n[n == len(MODEL_ORDER)].index)]


def ranks(df: pd.DataFrame, col: str) -> pd.DataFrame:
    piv = df.pivot_table(index="dataset_id", columns="model", values=col)
    return piv.rank(axis=1, ascending=False)


# ------------------------------------------------------------------------------------------- figures
def fig_to_b64(fig, name: str) -> str:
    fig.savefig(FIG_DIR / f"{name}.png", dpi=130, bbox_inches="tight")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def cd_diagram(mean_rank: pd.Series, cd: float, title: str) -> plt.Figure:
    """Critical-difference diagram: models whose mean ranks differ by less than CD are joined by a bar."""
    mr = mean_rank.sort_values()
    k = len(mr)
    fig, ax = plt.subplots(figsize=(9, 0.42 * k + 1.6))
    ax.set_xlim(1, k); ax.set_ylim(-k - 1, 1.5)
    ax.invert_xaxis()
    ax.set_yticks([]); ax.set_xticks(range(1, k + 1)); ax.xaxis.tick_top()
    for s in ("left", "right", "bottom"):
        ax.spines[s].set_visible(False)
    for i, (name, r) in enumerate(mr.items()):
        y = -i - 1
        ax.plot([r, r], [0, y], color="#555", lw=0.8)
        ax.plot(r, 0, "o", color="#2a6fb0", ms=5)
        ax.text(1 - 0.1 if i >= k / 2 else k + 0.1, y, f"{name} ({r:.2f})", va="center",
                ha="left" if i >= k / 2 else "right", fontsize=9)
        ax.plot([r, 1 - 0.05 if i >= k / 2 else k + 0.05], [y, y], color="#555", lw=0.8)
    # cliques: maximal groups of consecutive models within CD
    vals, names = mr.values, list(mr.index)
    cliques, last_end = [], -1
    for i in range(k):
        j = i
        while j + 1 < k and vals[j + 1] - vals[i] < cd:
            j += 1
        if j > i and j > last_end:
            cliques.append((i, j)); last_end = j
    for n, (i, j) in enumerate(cliques):
        ya = 0.35 + 0.22 * n
        ax.plot([vals[i] - 0.03, vals[j] + 0.03], [ya, ya], color="#d0482f", lw=3, solid_capstyle="round")
    ax.plot([k, k - cd], [1.3, 1.3], color="k", lw=1.5)
    ax.text(k - cd / 2, 1.35, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=9)
    ax.set_title(title, pad=28, fontsize=11)
    return fig


# --------------------------------------------------------------------------------------------- RQ1
def rq1(med: pd.DataFrame) -> tuple[dict, dict, dict]:
    blk = complete_block(med)
    n_ds = blk.dataset_id.nunique()
    out, tables, figs = {"n_datasets": n_ds}, {}, {}
    mean_ranks = pd.DataFrame({f"cv_{m}": ranks(blk, f"cv_{m}_mean").mean() for m in METRICS})
    mean_ranks["mean_rank_cv"] = mean_ranks.mean(axis=1)
    mean_ranks["mean_rank_test"] = pd.DataFrame({m: ranks(blk, f"test_{m}").mean() for m in METRICS}).mean(axis=1)
    tables["mean_ranks"] = mean_ranks.sort_values("mean_rank_cv").round(2)
    # wins (test set, ties count for all)
    wins = pd.DataFrame(0, index=MODEL_ORDER, columns=METRICS)
    for ds, sub in blk.groupby("dataset_id"):
        for m in METRICS:
            best = sub[f"test_{m}"].max()
            for mod in sub.loc[np.isclose(sub[f"test_{m}"], best), "model"]:
                wins.loc[mod, m] += 1
    wins["total"] = wins.sum(axis=1)
    tables["wins_test"] = wins.sort_values("total", ascending=False)
    # Friedman + Nemenyi
    fr = {}
    k = len(MODEL_ORDER)
    cd = Q_NEMENYI[k] * np.sqrt(k * (k + 1) / (6 * n_ds)) if n_ds >= 2 else np.nan
    for col in ["cv_f1_mean", "cv_roc_auc_mean", "cv_auprc_mean", "test_f1", "test_roc_auc"]:
        piv = blk.pivot_table(index="dataset_id", columns="model", values=col)[MODEL_ORDER]
        if n_ds >= 3:
            st, p = stats.friedmanchisquare(*[piv[c].values for c in piv.columns])
        else:
            st, p = np.nan, np.nan
        r = piv.rank(axis=1, ascending=False).mean().sort_values()
        fr[col] = {"chi2": round(float(st), 3), "p_value": float(p), "significant": bool(p < 0.05),
                   "mean_ranks": r.round(2).to_dict(), "best": r.index[0],
                   "not_significantly_worse_than_best": [m for m in r.index if r[m] - r.iloc[0] < cd]}
    out["friedman"] = fr
    out["nemenyi_cd"] = round(float(cd), 3)
    for col, lab in [("cv_f1_mean", "CV F1"), ("cv_roc_auc_mean", "CV ROC-AUC")]:
        r = pd.Series(fr[col]["mean_ranks"])
        figs[f"cd_{col}"] = fig_to_b64(cd_diagram(r, cd, f"Mean rank on {lab} over {n_ds} datasets "
                                                          f"(Friedman p = {fr[col]['p_value']:.2g}, Nemenyi)"),
                                       f"cd_{col}")
    # ensembles vs references (best of each group, per dataset)
    piv = blk.pivot_table(index="dataset_id", columns="model", values="cv_f1_mean")
    ens = [m for m in MODEL_ORDER if m not in REFERENCE_MODELS]
    gain = piv[ens].max(axis=1) - piv[REFERENCE_MODELS].max(axis=1)
    w = stats.wilcoxon(gain, zero_method="zsplit") if n_ds >= 5 and (gain != 0).any() else None
    out["ensemble_vs_reference"] = {"mean_gain_cv_f1": round(float(gain.mean()), 4),
                                    "median_gain_cv_f1": round(float(gain.median()), 4),
                                    "datasets_where_ensemble_better": int((gain > 0.001).sum()),
                                    "datasets_tied": int((gain.abs() <= 0.001).sum()),
                                    "datasets_where_reference_better": int((gain < -0.001).sum()),
                                    "wilcoxon_p": float(w.pvalue) if w else None}
    tables["ensemble_gain"] = gain.rename("best ensemble - best reference (CV F1)").sort_values().round(4).to_frame()
    # each ensemble vs logistic regression (paired over datasets)
    rows = []
    for m in ens + ["DecisionTree (ref)"]:
        d = piv[m] - piv["LogisticRegression (ref)"]
        p = stats.wilcoxon(d, zero_method="zsplit").pvalue if n_ds >= 5 and (d != 0).any() else np.nan
        rows.append({"model": m, "mean diff vs LR (CV F1)": d.mean(), "wins": int((d > 0.001).sum()),
                     "ties": int((d.abs() <= 0.001).sum()), "losses": int((d < -0.001).sum()), "wilcoxon p": p})
    tables["vs_logistic_regression"] = pd.DataFrame(rows).set_index("model").round(4)
    # families: best model of each family per dataset, ranked
    fam = blk.groupby(["dataset_id", "family"])["cv_f1_mean"].max().unstack()
    tables["family_mean_rank"] = fam.rank(axis=1, ascending=False).mean().sort_values().round(2).to_frame("mean rank (CV F1)")
    out["family_ranking"] = tables["family_mean_rank"].iloc[:, 0].to_dict()
    # per-disease view
    blk2 = blk.assign(disease=blk.dataset_id.str.split("_").str[0])
    tables["cv_f1_by_disease"] = (blk2.pivot_table(index="model", columns="disease", values="cv_f1_mean")
                                  .reindex(MODEL_ORDER).round(3))
    # heatmap of CV F1, dataset x model
    piv_f1 = blk.pivot_table(index="dataset_id", columns="model", values="cv_f1_mean")[MODEL_ORDER]
    order = [s for s in SPECS_BY_ID if s in piv_f1.index]
    fig, ax = plt.subplots(figsize=(11, 0.42 * len(order) + 1.5))
    sns.heatmap(piv_f1.loc[order], annot=True, fmt=".3f", cmap="viridis", ax=ax, cbar_kws={"label": "CV F1"})
    ax.set_title("CV F1 (mean of 5 folds), median imputation"); ax.set_xlabel(""); ax.set_ylabel("")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    figs["heatmap_cv_f1"] = fig_to_b64(fig, "heatmap_cv_f1")
    out["overall_mean_rank_cv"] = tables["mean_ranks"]["mean_rank_cv"].to_dict()
    out["top3_cv"] = list(tables["mean_ranks"].index[:3])
    return out, tables, figs


# --------------------------------------------------------------------------------------------- RQ2
def rq2(med: pd.DataFrame, summaries: dict) -> tuple[dict, dict, dict]:
    blk = complete_block(med)
    out, tables, figs = {}, {}, {}
    g = blk.groupby("model")
    t = pd.DataFrame({"mean test recall": g.test_recall.mean(), "mean test precision": g.test_precision.mean(),
                      "mean CV recall": g.cv_recall_mean.mean(), "mean CV precision": g.cv_precision_mean.mean(),
                      "mean |recall - precision| (CV)": (blk.cv_recall_mean - blk.cv_precision_mean).abs().groupby(blk.model).mean(),
                      "mean CV AUPRC": g.cv_auprc_mean.mean(),
                      "missed cases (FN, test, total)": g.test_fn.sum(), "false alarms (FP, test, total)": g.test_fp.sum()})
    tables["recall_precision"] = t.reindex(MODEL_ORDER).round(3)
    out["highest_mean_cv_recall"] = t["mean CV recall"].idxmax()
    out["best_balance"] = t["mean |recall - precision| (CV)"].idxmin()
    out["fewest_missed_cases"] = t["missed cases (FN, test, total)"].idxmin()
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for m, r in t.iterrows():
        ax.scatter(r["mean CV precision"], r["mean CV recall"], s=60)
        ax.annotate(m, (r["mean CV precision"], r["mean CV recall"]), fontsize=8, xytext=(4, 3), textcoords="offset points")
    lo = min(t["mean CV precision"].min(), t["mean CV recall"].min()) - 0.02
    ax.plot([lo, 1], [lo, 1], ls="--", c="grey", lw=1)
    ax.set_xlabel("mean CV precision"); ax.set_ylabel("mean CV recall (sensitivity)")
    ax.set_title("Recall vs precision, mean over the datasets")
    figs["recall_precision"] = fig_to_b64(fig, "recall_precision")
    # threshold analysis (median runs)
    rows = []
    for (ds, imp), s in summaries.items():
        if imp != "median" or ds not in blk.dataset_id.values:
            continue
        th = s["threshold"]
        rows.append({"dataset_id": ds, "model (best CV F1)": th["model"], "threshold": round(th["tuned_threshold"], 3),
                     "recall @0.5": th["default"]["recall"], "recall @tuned": th["tuned"]["recall"],
                     "precision @0.5": th["default"]["precision"], "precision @tuned": th["tuned"]["precision"],
                     "FN @0.5": th["default"]["fn"], "FN @tuned": th["tuned"]["fn"],
                     "FP @0.5": th["default"]["fp"], "FP @tuned": th["tuned"]["fp"]})
    if rows:
        th = pd.DataFrame(rows).set_index("dataset_id").sort_index()
        tables["threshold"] = th.round(3)
        changed = th[th["threshold"] < 0.5]
        out["threshold"] = {"datasets_where_threshold_lowered": len(changed),
                            "missed_cases_default": int(th["FN @0.5"].sum()), "missed_cases_tuned": int(th["FN @tuned"].sum()),
                            "false_alarms_default": int(th["FP @0.5"].sum()), "false_alarms_tuned": int(th["FP @tuned"].sum())}
    return out, tables, figs


# --------------------------------------------------------------------------------------------- RQ3
def characteristics(summaries: dict) -> pd.DataFrame:
    val = {}
    vp = OUTPUTS / "validation.json"
    if vp.exists():
        val = {d["dataset_id"]: d for d in json.loads(vp.read_text())["datasets"]}
    rows = []
    for (ds, imp), s in summaries.items():
        if imp != "median":
            continue
        p = s["positive_rate"]
        v = val.get(ds, {})
        raw_rows = v.get("checks", {}).get("raw_rows", np.nan)
        rows.append({"dataset_id": ds, "n_rows": s["n_rows"], "n_features": s["n_features"],
                     "log10_rows": np.log10(s["n_rows"]), "rows_per_feature": s["n_rows"] / s["n_features"],
                     "imbalance_ratio": max(p, 1 - p) / min(p, 1 - p), "minority_pct": 100 * min(p, 1 - p),
                     "positive_pct": 100 * p,
                     "missing_pct": v.get("profile", {}).get("missing_pct", np.nan),
                     "rows_removed_pct": 100 * (raw_rows - s["n_rows"]) / raw_rows if raw_rows == raw_rows else np.nan})
    return pd.DataFrame(rows).set_index("dataset_id")


def rq3(med: pd.DataFrame, summaries: dict) -> tuple[dict, dict, dict]:
    blk = complete_block(med)
    out, tables, figs = {}, {}, {}
    ch = characteristics(summaries)
    ch = ch.loc[ch.index.intersection(blk.dataset_id.unique())]
    piv = blk.pivot_table(index="dataset_id", columns="model", values="cv_f1_mean")
    ens = [m for m in MODEL_ORDER if m not in REFERENCE_MODELS]
    perf = pd.DataFrame({"best CV F1": piv.max(axis=1),
                         "best CV ROC-AUC": blk.pivot_table(index="dataset_id", columns="model", values="cv_roc_auc_mean").max(axis=1),
                         "spread CV F1 (max-min)": piv.max(axis=1) - piv.min(axis=1),
                         "ensemble gain (CV F1)": piv[ens].max(axis=1) - piv[REFERENCE_MODELS].max(axis=1),
                         "mean CV F1 std": blk.groupby("dataset_id").cv_f1_std.mean()})
    # F1 of the trivial classifier that predicts "disease" for everyone: 2p / (1 + p). A model is only useful
    # if it clearly beats it (F1 rewards predicting the majority class when the positives are the majority).
    p = ch["positive_pct"] / 100
    perf["F1 always-positive"] = 2 * p / (1 + p)
    perf["F1 lift over always-positive"] = perf["best CV F1"] - perf["F1 always-positive"]
    out["near_trivial_datasets"] = perf.index[perf["F1 lift over always-positive"] < 0.03].tolist()
    perf["winner (CV F1)"] = piv.idxmax(axis=1)
    feat = ["log10_rows", "n_features", "rows_per_feature", "imbalance_ratio", "missing_pct", "rows_removed_pct"]
    tables["characteristics"] = ch.join(perf).sort_values("n_rows").round(3)
    outcomes = [c for c in perf.columns if c not in ("winner (CV F1)", "F1 always-positive")]
    rho = pd.DataFrame(index=feat, columns=outcomes, dtype=float)
    pv = rho.copy()
    for f in feat:
        for o in outcomes:
            d = pd.concat([ch[f], perf[o]], axis=1).dropna()
            if len(d) >= 5:
                r, p = stats.spearmanr(d.iloc[:, 0], d.iloc[:, 1])
                rho.loc[f, o], pv.loc[f, o] = r, p
    tables["spearman_rho"] = rho.round(2)
    tables["spearman_p"] = pv.round(3)
    out["significant_correlations"] = [
        {"characteristic": f, "outcome": o, "rho": round(float(rho.loc[f, o]), 2), "p": round(float(pv.loc[f, o]), 4)}
        for f in feat for o in rho.columns if pv.loc[f, o] < 0.05]
    # does a model's rank depend on a characteristic?
    rk = ranks(blk, "cv_f1_mean")
    mrho = pd.DataFrame(index=MODEL_ORDER, columns=feat, dtype=float)
    for m in MODEL_ORDER:
        for f in feat:
            d = pd.concat([ch[f], rk[m]], axis=1).dropna()
            if len(d) >= 5:
                mrho.loc[m, f] = stats.spearmanr(d.iloc[:, 0], d.iloc[:, 1])[0]
    tables["rank_vs_characteristic"] = mrho.round(2)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, f, lab in zip(axes, ["log10_rows", "imbalance_ratio", "rows_per_feature"],
                          ["log10(rows)", "imbalance ratio", "rows per feature"]):
        x = ch[f]; y = perf["best CV F1"]
        ax.scatter(x, y, c="#2a6fb0")
        for ds in ch.index:
            ax.annotate(SPECS_BY_ID[ds].code, (x[ds], y[ds]), fontsize=7, xytext=(3, 2), textcoords="offset points")
        r = rho.loc[f, "best CV F1"]
        ax.set_xlabel(lab); ax.set_ylabel("best CV F1"); ax.set_title(f"Spearman rho = {r:.2f}")
    figs["characteristics"] = fig_to_b64(fig, "characteristics_vs_f1")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.heatmap(mrho.astype(float), annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax)
    ax.set_title("Spearman rho between a dataset characteristic and each model's rank\n"
                 "(negative = the model ranks better when the characteristic is larger)")
    figs["rank_vs_char"] = fig_to_b64(fig, "rank_vs_characteristic")
    return out, tables, figs


# --------------------------------------------------------------------------------------------- RQ4
def rq4(all_runs: pd.DataFrame, summaries: dict) -> tuple[dict, dict, dict]:
    out, tables, figs = {}, {}, {}
    ann = all_runs[all_runs.imputation == "ann"]
    if ann.empty:
        return {"available": False}, tables, figs
    med = all_runs[all_runs.imputation == "median"]
    keys = ["dataset_id", "model"]
    cols = ["cv_f1_mean", "cv_roc_auc_mean", "cv_recall_mean", "test_f1", "test_roc_auc"]
    m = ann[keys + cols + ["missing_pct"]].merge(med[keys + cols], on=keys, suffixes=("_ann", "_median"))
    for c in cols:
        m[f"delta_{c}"] = m[f"{c}_ann"] - m[f"{c}_median"]
    res = {"available": True, "n_datasets": int(m.dataset_id.nunique()), "n_pairs": int(len(m))}
    for c in ["cv_f1_mean", "cv_roc_auc_mean", "test_f1"]:
        d = m[f"delta_{c}"]
        p = stats.wilcoxon(d, zero_method="zsplit").pvalue if (d != 0).any() and len(d) >= 5 else np.nan
        res[c] = {"mean_delta": round(float(d.mean()), 4), "median_delta": round(float(d.median()), 4),
                  "ann_better": int((d > 0.001).sum()), "tied": int((d.abs() <= 0.001).sum()),
                  "median_better": int((d < -0.001).sum()), "wilcoxon_p": float(p)}
    per_ds = m.groupby("dataset_id").agg(missing_pct=("missing_pct", "first"),
                                         delta_cv_f1=("delta_cv_f1_mean", "mean"),
                                         delta_cv_auc=("delta_cv_roc_auc_mean", "mean"),
                                         best_cv_f1_median=("cv_f1_mean_median", "max"),
                                         best_cv_f1_ann=("cv_f1_mean_ann", "max"))
    # direct imputation error (hidden observed cells)
    q = {ds: s["imputation_quality"] for (ds, imp), s in summaries.items() if imp == "ann" and "imputation_quality" in s}
    if q:
        per_ds["nrmse_median"] = pd.Series({d: v["median"]["nrmse"] for d, v in q.items()})
        per_ds["nrmse_ann"] = pd.Series({d: v["ann"]["nrmse"] for d, v in q.items()})
        per_ds["discrete_acc_median"] = pd.Series({d: v["median"]["discrete_acc"] for d, v in q.items()})
        per_ds["discrete_acc_ann"] = pd.Series({d: v["ann"]["discrete_acc"] for d, v in q.items()})
        e = per_ds[["nrmse_median", "nrmse_ann"]].dropna()
        res["imputation_error"] = {
            "datasets_with_continuous_missing": int(len(e)),
            "ann_lower_nrmse": int((e.nrmse_ann < e.nrmse_median).sum()),
            "mean_nrmse_median": round(float(e.nrmse_median.mean()), 3),
            "mean_nrmse_ann": round(float(e.nrmse_ann.mean()), 3),
            "wilcoxon_p": float(stats.wilcoxon(e.nrmse_ann, e.nrmse_median).pvalue) if len(e) >= 5 else None}
    if len(per_ds) >= 5:
        r, p = stats.spearmanr(per_ds.missing_pct, per_ds.delta_cv_f1)
        res["missing_pct_vs_gain"] = {"rho": round(float(r), 2), "p": round(float(p), 3)}
    tables["imputation_per_dataset"] = per_ds.sort_values("missing_pct", ascending=False).round(4)
    tables["imputation_per_model"] = (m.groupby("model")[["delta_cv_f1_mean", "delta_cv_roc_auc_mean", "delta_test_f1"]]
                                      .mean().reindex(MODEL_ORDER).round(4))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
    sns.boxplot(data=m, x="dataset_id", y="delta_cv_f1_mean", ax=axes[0], color="#9ecae1")
    axes[0].axhline(0, c="k", lw=1); axes[0].set_xlabel(""); axes[0].set_ylabel("CV F1: ANN - median")
    axes[0].set_title("Effect of ANN imputation per dataset (8 models each)")
    plt.setp(axes[0].get_xticklabels(), rotation=35, ha="right")
    if q:
        e = per_ds[["nrmse_median", "nrmse_ann"]].dropna()
        x = np.arange(len(e))
        axes[1].bar(x - 0.2, e.nrmse_median, 0.4, label="median"); axes[1].bar(x + 0.2, e.nrmse_ann, 0.4, label="ANN")
        axes[1].set_xticks(x); axes[1].set_xticklabels(e.index, rotation=35, ha="right")
        axes[1].axhline(1, c="grey", ls="--", lw=1)
        axes[1].set_ylabel("normalised RMSE on hidden values"); axes[1].legend()
        axes[1].set_title("Imputation error (lower is better)")
    figs["imputation"] = fig_to_b64(fig, "imputation_effect")
    return res, tables, figs


# ------------------------------------------------------------------------------------------- report
def _html_table(df: pd.DataFrame) -> str:
    return df.to_html(classes="t", border=0, float_format=lambda v: f"{v:.3f}", na_rep="-")


def write_html(summary: dict, tables: dict, figs: dict, path) -> None:
    css = """body{font-family:Segoe UI,Arial,sans-serif;max-width:1150px;margin:24px auto;padding:0 18px;color:#222}
    h1{font-size:26px} h2{margin-top:36px;border-bottom:2px solid #2a6fb0;padding-bottom:4px} h3{margin-top:22px}
    table.t{border-collapse:collapse;font-size:12.5px;margin:8px 0 14px} .t th,.t td{border:1px solid #ddd;padding:3px 7px;text-align:right}
    .t th{background:#f1f5fa} .t td:first-child,.t th:first-child{text-align:left} img{max-width:100%}
    .kpi{display:inline-block;background:#f1f5fa;border-radius:6px;padding:8px 14px;margin:4px 8px 4px 0}
    .kpi b{font-size:18px;display:block} code{background:#f4f4f4;padding:1px 4px}"""
    r1, r2, r3, r4 = (summary.get(k, {}) for k in ("rq1", "rq2", "rq3", "rq4"))
    fr = r1.get("friedman", {}).get("cv_f1_mean", {})
    ev = r1.get("ensemble_vs_reference", {})
    kpis = [("datasets", r1.get("n_datasets")), ("runs", summary.get("n_runs")),
            ("best mean rank (CV)", ", ".join(r1.get("top3_cv", [])[:1])),
            ("Friedman p (CV F1)", f"{fr.get('p_value', float('nan')):.3g}"),
            ("ensemble beats references on", f"{ev.get('datasets_where_ensemble_better', '-')} / {r1.get('n_datasets')} datasets")]
    h = [f"<html><head><meta charset='utf-8'><title>Ensemble learning - 16 datasets</title><style>{css}</style></head><body>",
         "<h1>Ensemble learning for disease prediction: results on the 16 datasets</h1>",
         f"<p>Generated {summary['generated_at']} by the TDSP pipeline (n8n workflow 3). Protocol v1.0 of the group "
         "(80/20 stratified split, GridSearchCV on F1 with 5 stratified folds, 6 metrics). "
         "Reference: Mahajan et al. (2024), <i>Health and Technology</i> 14(3), 597-613.</p>",
         "".join(f"<div class='kpi'>{k}<b>{v}</b></div>" for k, v in kpis)]
    h += ["<h2>RQ1 - Which technique performs best across the datasets?</h2>",
          f"<p>Friedman test on CV F1: chi2 = {fr.get('chi2')}, p = {fr.get('p_value', float('nan')):.3g}. "
          f"Nemenyi critical difference (alpha = 0.05) = {r1.get('nemenyi_cd')} rank. Models joined by a red bar are "
          "not significantly different.</p>"]
    for k in ("cd_cv_f1_mean", "cd_cv_roc_auc_mean", "heatmap_cv_f1"):
        if k in figs:
            h.append(f"<img src='data:image/png;base64,{figs[k]}'>")
    for k, t in [("mean_ranks", "Mean ranks (1 = best)"), ("wins_test", "Wins on the test set (ties count for all)"),
                 ("vs_logistic_regression", "Each model vs logistic regression (CV F1, paired over datasets)"),
                 ("family_mean_rank", "Families (best model of each family per dataset)"),
                 ("cv_f1_by_disease", "Mean CV F1 per disease")]:
        if k in tables:
            h += [f"<h3>{t}</h3>", _html_table(tables[k])]
    h += ["<h2>RQ2 - Recall vs precision (missed diagnoses)</h2>"]
    if "recall_precision" in figs:
        h.append(f"<img src='data:image/png;base64,{figs['recall_precision']}'>")
    for k, t in [("recall_precision", "Recall / precision per model"),
                 ("threshold", "Decision threshold tuned out-of-fold for 90 % recall (best-CV model per dataset)")]:
        if k in tables:
            h += [f"<h3>{t}</h3>", _html_table(tables[k])]
    h += ["<h2>RQ3 - Influence of the dataset characteristics</h2>"]
    for k in ("characteristics", "rank_vs_char"):
        if k in figs:
            h.append(f"<img src='data:image/png;base64,{figs[k]}'>")
    for k, t in [("characteristics", "Characteristics and performance per dataset"),
                 ("spearman_rho", "Spearman rho (characteristic vs outcome)"), ("spearman_p", "p-values")]:
        if k in tables:
            h += [f"<h3>{t}</h3>", _html_table(tables[k])]
    h += ["<h2>RQ4 - ANN imputation vs median imputation</h2>"]
    if r4.get("available"):
        c = r4["cv_f1_mean"]
        h.append(f"<p>{r4['n_datasets']} datasets with missing values, {r4['n_pairs']} (dataset, model) pairs. "
                 f"CV F1 change with ANN imputation: mean {c['mean_delta']:+.4f}; ANN better on {c['ann_better']}, "
                 f"tied on {c['tied']}, median better on {c['median_better']} pairs (Wilcoxon p = {c['wilcoxon_p']:.3g}).</p>")
        if "imputation" in figs:
            h.append(f"<img src='data:image/png;base64,{figs['imputation']}'>")
        for k, t in [("imputation_per_dataset", "Per dataset"), ("imputation_per_model", "Per model (mean change)")]:
            if k in tables:
                h += [f"<h3>{t}</h3>", _html_table(tables[k])]
    else:
        h.append("<p>No ANN run available yet.</p>")
    ex = summary.get("extra", {})
    n, sm = ex.get("nested"), ex.get("smote")
    extra = [("nested", "Nested cross-validation (tuning and scoring on different patients)",
              n and f"The usual CV F1 is {n['mean_gap']:+.4f} higher on average. Best mean rank: {n['best_model']} ({n['best_rank']:.2f}), "
                    f"Friedman p = {n['friedman_p']:.3g}. Same best model on {n['same_best_model']} of {n['n_datasets']} datasets."),
             ("smote_per_dataset", "SMOTE on the imbalanced datasets (mean change over the 8 models)",
              sm and f"F1 better on {sm['datasets_f1_better']} of {sm['n_datasets']} datasets (Wilcoxon p = {sm['f1_wilcoxon_p']:.3g}); mean change: "
                     f"F1 {sm['mean_f1_change']:+.3f}, recall {sm['mean_recall_change']:+.3f}, precision {sm['mean_precision_change']:+.3f}, AUC {sm['mean_roc_auc_change']:+.3f}."),
             ("smote_per_model", "SMOTE per model (mean change over the datasets)", None),
             ("explainability", "What the best model looks at (Shapley values, mean effect on the risk in points)", None),
             ("article", "Accuracy next to the article (Mahajan et al. 2024, Table 3)",
              "Our score is the best of the 6 shared techniques on our clean test set. The article gives no protocol for duplicates or leaking columns.")]
    h.append("<h2>Extra checks</h2>")
    for k, t, text in extra:
        if k in tables:
            h += [f"<h3>{t}</h3>", f"<p>{text}</p>" if text else "", _html_table(tables[k])]
    h.append("</body></html>")
    path.write_text("\n".join(h), encoding="utf-8")


def write_markdown(summary: dict, tables: dict, path) -> None:
    def md(df):
        return df.to_markdown(floatfmt=".3f") if hasattr(df, "to_markdown") else df.to_string()
    lines = ["# Model report (generated)", "",
             f"*Generated {summary['generated_at']} by `tdsp_ensemble analyze` (n8n workflow 3). "
             "Full report with figures: `outputs/reports/report.html`. Discussion: `docs/project/exit_report.md`.*", ""]
    for k, t in [("mean_ranks", "RQ1 - Mean ranks (1 = best)"), ("vs_logistic_regression", "RQ1 - Models vs logistic regression"),
                 ("family_mean_rank", "RQ1 - Families"), ("cv_f1_by_disease", "RQ1 - Mean CV F1 per disease"),
                 ("recall_precision", "RQ2 - Recall / precision"), ("threshold", "RQ2 - Threshold tuned for 90 % recall"),
                 ("characteristics", "RQ3 - Dataset characteristics and performance"), ("spearman_rho", "RQ3 - Spearman rho"),
                 ("imputation_per_dataset", "RQ4 - ANN vs median imputation per dataset"),
                 ("imputation_per_model", "RQ4 - ANN vs median imputation per model"),
                 ("nested", "Extra - Nested cross-validation"), ("smote_per_dataset", "Extra - SMOTE, mean change per dataset"),
                 ("smote_per_model", "Extra - SMOTE, mean change per model"), ("explainability", "Extra - Most important variables of the best model (points of risk)"),
                 ("article", "Extra - Accuracy next to the article")]:
        if k in tables:
            try:
                body = tables[k].to_markdown(floatfmt=".3f")
            except ImportError:
                body = "```\n" + tables[k].to_string() + "\n```"
            lines += [f"## {t}", "", body, ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def analyze() -> dict:
    runs, summaries = load_runs()
    runs.to_csv(RESULTS_DIR / "all_results.csv", index=False)
    med = runs[runs.imputation == "median"]
    s1, t1, f1 = rq1(med)
    s2, t2, f2 = rq2(med, summaries)
    s3, t3, f3 = rq3(med, summaries)
    s4, t4, f4 = rq4(runs, summaries)
    from .extras import extra_checks
    s5, t5 = extra_checks(med)
    tables = {**t1, **t2, **t3, **t4, **t5}
    figs = {**f1, **f2, **f3, **f4}
    summary = {"generated_at": datetime.now().isoformat(timespec="seconds"), "n_runs": int(len(summaries)),
               "datasets_median": int(med.dataset_id.nunique()),
               "datasets_ann": int(runs[runs.imputation == "ann"].dataset_id.nunique()),
               "rq1": s1, "rq2": s2, "rq3": s3, "rq4": s4, "extra": s5,
               "best_per_dataset": med.loc[med.groupby("dataset_id").cv_f1_mean.idxmax(), ["dataset_id", "model", "cv_f1_mean"]]
                                      .round(4).to_dict("records"),
               "report": "outputs/reports/report.html"}
    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    for k, t in tables.items():
        t.to_csv(RESULTS_DIR / f"table_{k}.csv")
    write_html(summary, tables, figs, REPORT_DIR / "report.html")
    write_markdown(summary, tables, DOCS_DIR / "model" / "model_report.md")
    return summary
