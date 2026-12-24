import pandas as pd

from config import NAMES, PROCESSED_DIR, RULES, YESNO, raw_path


def text_columns(df):
    return df.select_dtypes(include=["object", "string"]).columns


def clean(name):
    rule = RULES[name]
    df = pd.read_csv(raw_path(name), encoding=rule.get("encoding", "utf-8"))
    target = rule.get("target", "target")
    if rule.get("strip"):
        for col in text_columns(df):
            df[col] = df[col].map(lambda x: x.strip() if isinstance(x, str) else x)
            if rule.get("lower"):
                df[col] = df[col].str.lower()
    for col, values in rule.get("fix", {}).items():
        df[col] = df[col].replace(values)
    if rule.get("dedup"):
        df = df.drop_duplicates()
    df = df.drop(columns=rule.get("drop", []), errors="ignore").dropna(subset=[target])
    for col in rule.get("numeric", []):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col, values in rule.get("nan", {}).items():
        df[col] = df[col].mask(df[col].isin(values))
    if rule.get("yesno"):
        for col in text_columns(df.drop(columns=target)):
            df[col] = df[col].map(YESNO)
    for col, mapping in rule.get("columns_map", {}).items():
        df[col] = df[col].map(mapping)
    if "map" in rule:
        if df[target].dtype.kind not in "iuf":
            df[target] = df[target].str.strip()
            if name == "kidney1":
                df[target] = df[target].str.lower()
        df[target] = df[target].map(rule["map"])
        if df[target].isna().any():
            raise ValueError(f"{name}: unknown value in the target column")
        df[target] = df[target].astype(int)
    if "max_missing" in rule:
        keep = (df.isna().mean() <= rule["max_missing"]) | (df.columns == target)
        df = df.loc[:, keep]
    return df.rename(columns={target: "target"}).reset_index(drop=True)


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for name in NAMES:
        df = clean(name)
        df.to_csv(PROCESSED_DIR / f"{name}.csv", index=False)
        print(f"{name}: {df.shape} {df['target'].value_counts().sort_index().to_dict()}")


if __name__ == "__main__":
    main()
