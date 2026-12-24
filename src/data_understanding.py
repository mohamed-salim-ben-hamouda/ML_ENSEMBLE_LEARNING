"""Phase 2: describe the 16 raw datasets without changing them."""
import matplotlib.pyplot as plt
import pandas as pd

from config import NAMES, RULES, raw_path

# rows and class sizes given by the reference article (Table 2); None = multiclass
ARTICLE_COUNTS = {
    "heart1": (1190, (629, 561)), "heart2": (303, (165, 138)), "heart3": (1025, (526, 499)),
    "heart4": (299, (96, 203)), "liver1": (345, (200, 145)), "liver2": (583, (167, 416)),
    "liver3": (450, (310, 140)), "diab1": (520, (320, 200)), "diab2": (768, (268, 500)),
    "diab3": (952, (267, 685)), "diab4": (1151, (611, 540)), "kidney1": (400, (150, 250)),
    "kidney2": (400, (250, 150)), "kidney3": (90, (45, 45)), "skin1": (10015, None),
    "skin2": (366, None)}


def load_raw(name):
    return pd.read_csv(raw_path(name), encoding=RULES[name].get("encoding", "utf-8"),
                       low_memory=False)


def class_counts(column):
    return column.dropna().astype(str).str.strip().str.lower().value_counts()


def matches(column, expected):
    """Same class sizes as the article, order ignored, 1 patient of tolerance."""
    found = sorted(class_counts(column))
    return len(found) == 2 and all(abs(a - b) <= 1 for a, b in zip(found, sorted(expected)))


def targets():
    """Target of each dataset, and the columns whose class sizes match the article."""
    rows = {}
    for name in NAMES:
        df, rule, (n_rows, expected) = load_raw(name), RULES[name], ARTICLE_COUNTS[name]
        rows[name] = {
            "rows": len(df), "article_rows": n_rows, "target": rule.get("target", "target"),
            "sick_values": [value for value, y in rule.get("map", {1: 1}).items() if y == 1]
            if expected else "multiclass",
            "article_classes": expected,
            "matching_columns": [c for c in df if matches(df[c], expected)] if expected else "-"}
    return pd.DataFrame(rows).T


def profile():
    """Quality of each dataset: duplicates, missing values, identifiers, balance."""
    rows = {}
    for name in NAMES:
        df = load_raw(name)
        target = RULES[name].get("target", "target")
        counts = class_counts(df[target].gt(0) if name == "heart2" else df[target])
        text = df.drop(columns=target).select_dtypes(exclude="number")
        rows[name] = {
            "rows": len(df), "columns": df.shape[1],
            "duplicate_%": round(100 * df.duplicated().mean(), 1),
            "missing_%": round(100 * df.isna().mean().mean(), 2),
            "placeholders": int(text.isin(["?", "\t?"]).sum().sum()),
            "target_missing": int(df[target].isna().sum()),
            "id_like_cols": [c for c in df if c in ("id", "Unnamed: 0", "image_id")],
            "text_features": text.shape[1],
            "imbalance_ratio": round(counts.max() / counts.min(), 2)}
    return pd.DataFrame(rows).T


def missing(top=12):
    """Columns with the most missing values."""
    share = {(n, c): v for n in NAMES for c, v in (100 * load_raw(n).isna().mean()).items()}
    return pd.Series(share, name="missing_%").sort_values(ascending=False).head(top).round(1)


def plot_balance():
    ratios = profile()["imbalance_ratio"].astype(float).sort_values()
    colors = ["#DD8452" if ratio > 2 else "#4C72B0" for ratio in ratios]
    ax = ratios.plot.barh(figsize=(8, 4), logx=True, color=colors)
    ax.axvline(2, color="grey", linestyle="--")
    ax.set(title="Imbalance ratio (orange: above 2)", xlabel="largest class / smallest class")
    plt.tight_layout()


def shared_patients():
    """Number of identical patients between the three heart datasets."""
    columns = ["age", "sex", "trestbps", "chol", "thalach", "oldpeak"]
    names = {"resting bp s": "trestbps", "cholesterol": "chol", "max heart rate": "thalach"}
    hearts = {name: load_raw(name).rename(columns=names)[columns].drop_duplicates()
              for name in ["heart1", "heart2", "heart3"]}
    return pd.DataFrame({a: {b: len(x.merge(y)) for b, y in hearts.items()}
                         for a, x in hearts.items()})


def heart_labels():
    """Labels of the same patients in heart2 and heart3."""
    merged = load_raw("heart2").merge(load_raw("heart3").drop_duplicates(),
                                      on=["age", "sex", "trestbps", "chol", "thalach", "oldpeak"])
    return pd.crosstab(merged["num"].gt(0).rename("heart2: sick"),
                       merged["target"].rename("heart3: raw target"))


def kidney_patients():
    """kidney1 and kidney2, same row: equal values, and what kidney2 has where kidney1 is empty."""
    first, second, rows = load_raw("kidney1"), load_raw("kidney2"), {}
    for a, b in {"sod": "Sod", "pot": "Pot", "hemo": "Hemo", "wc": "Wbcc", "rc": "Rbcc"}.items():
        known = pd.to_numeric(first[a], errors="coerce")
        rows[b] = {"same_value_%": 100 * (known == second[b])[known.notna()].mean(),
                   "empty_in_kidney1": known.isna().sum(),
                   "written_in_kidney2": second[b][known.isna()].unique()}
    return pd.DataFrame(rows).T
