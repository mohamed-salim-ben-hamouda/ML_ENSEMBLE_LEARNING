"""DS1 ranking, DS3 (dataset characteristics), recommendation and comparison with the article."""
import ast

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, spearmanr, studentized_range, wilcoxon

from config import ARTICLE, NAMES, REPORTS_DIR
from training import load_data

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def load_results(reference=False):
    """Results of the 12 ensembles, or of the 2 simple reference models."""
    files = [pd.read_csv(REPORTS_DIR / f"results_{name}.csv") for name in NAMES]
    results = pd.concat(files, ignore_index=True)
    return results[results["balanced"] & ((results["family"] == "reference") == reference)]


def characteristics():
    rows = {}
    for name in NAMES:
        X, y, _ = load_data(name)
        counts = y.value_counts()
        rows[name] = {"rows": len(X), "features": X.shape[1],
                      "imbalance_ratio": counts.max() / counts.min(),
                      "missing_%": 100 * X.isna().mean().mean()}
    return pd.DataFrame(rows).T


def ranks(results):
    table = results.pivot(index="dataset", columns="method", values="f1")
    return table.rank(axis=1, ascending=False)


def recommend(disease, top=3):
    """recommend("heart") -> the methods with the best average rank for this disease."""
    results = load_results()
    results = results[results["dataset"].str.startswith(disease)]
    table = results.groupby("method")[["accuracy", "recall", "f1", "roc_auc"]].mean()
    table.insert(0, "avg_rank", ranks(results).mean())
    return table.sort_values("avg_rank").head(top).round(3)


def critical_difference(k, n):
    """Nemenyi test: two methods differ only if their average ranks differ by more than this."""
    return studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2) * np.sqrt(k * (k + 1) / (6 * n))


def vs_reference(results):
    """Each ensemble against each simple model: F1 difference, wins and Wilcoxon test."""
    ours = results.pivot(index="dataset", columns="method", values="f1")
    simple = load_results(reference=True).pivot(index="dataset", columns="method", values="f1")
    rows = []
    for reference in simple:
        for method in ours:
            gap = ours[method] - simple[reference]
            rows.append({"reference": reference, "method": method, "f1_gain": gap.mean(),
                         "wins": (gap > 0).sum(), "losses": (gap < 0).sum(),
                         "p_value": wilcoxon(gap).pvalue})
    return pd.DataFrame(rows).sort_values(["reference", "f1_gain"], ascending=[False, False])


def influence(results, profile):
    """DS3: Spearman correlation between dataset characteristics and performance."""
    outcomes = {"best_f1": results.groupby("dataset")["f1"].max()}
    family = results.assign(rank=ranks(results).stack().reindex(
        pd.MultiIndex.from_frame(results[["dataset", "method"]])).to_numpy())
    for name, group in family.groupby("family"):
        outcomes[f"{name}_rank"] = group.groupby("dataset")["rank"].mean()
    rows = []
    for char in profile:
        for outcome, values in outcomes.items():
            rho, p = spearmanr(profile[char], values.reindex(profile.index))
            rows.append({"characteristic": char, "outcome": outcome, "rho": rho, "p_value": p})
    return pd.DataFrame(rows)


def plot_confusion(best):
    fig, axes = plt.subplots(4, 4, figsize=(13, 13))
    for ax, (_, row) in zip(axes.flat, best.iterrows()):
        matrix = ast.literal_eval(row["confusion_matrix"])
        ax.imshow(matrix, cmap="Blues", alpha=0.6)
        for i, line in enumerate(matrix):
            for j, value in enumerate(line):
                ax.text(j, i, value, ha="center", va="center", fontsize=8)
        ax.set(title=f"{row['dataset']} ({row['method']})", xlabel="predicted", ylabel="true",
               xticks=range(len(matrix)), yticks=range(len(matrix)))
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "confusion_matrices.png", dpi=110)


def main():
    results, profile = load_results(), characteristics()
    ranking = results.groupby(["family", "method"])[["accuracy", "precision", "recall", "f1",
                                                     "roc_auc"]].mean().reset_index("family")
    ranking.insert(1, "avg_rank", ranks(results).mean())
    limit = critical_difference(len(ranking), len(NAMES))
    ranking.insert(2, "tied_with_best", ranking["avg_rank"] - ranking["avg_rank"].min() < limit)
    ranking.sort_values("avg_rank").round(3).to_csv(REPORTS_DIR / "ranking.csv")
    p = friedmanchisquare(*[column for _, column in ranks(results).items()]).pvalue
    print(f"Friedman test: p = {p:.4f}, Nemenyi critical difference = {limit:.2f} ranks")
    vs_reference(results).round(3).to_csv(REPORTS_DIR / "vs_reference.csv", index=False)
    profile.round(2).to_csv(REPORTS_DIR / "characteristics.csv", index_label="dataset")
    influence(results, profile).round(3).to_csv(REPORTS_DIR / "ds3_influence.csv", index=False)
    best = results.loc[results.groupby("dataset")["accuracy"].idxmax()].set_index("dataset")
    article = pd.DataFrame({"article": ARTICLE, "ours": best["accuracy"], "method": best["method"]})
    article.insert(2, "difference", article["ours"] - article["article"])
    article.loc[NAMES].round(3).to_csv(REPORTS_DIR / "vs_article.csv", index_label="dataset")
    best_f1 = results.loc[results.groupby("dataset")["f1"].idxmax()].set_index("dataset").loc[NAMES]
    plot_confusion(best_f1.reset_index())
    diseases = ["heart", "liver", "diab", "kidney", "skin"]
    pd.concat({d: recommend(d) for d in diseases}, names=["disease"]).to_csv(
        REPORTS_DIR / "recommendations.csv")


if __name__ == "__main__":
    main()
