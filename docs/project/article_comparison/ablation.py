import pandas as pd, numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score
from tdsp_ensemble import datasets as D

def acc(X, y):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    m = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1))
    return 100 * accuracy_score(yte, m.fit(Xtr, ytr).predict(Xte))

def encode(df):
    df = df.copy()
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = pd.factorize(df[c])[0]
    return df.astype(float)

clean = {c: acc(*D.load_prepared(D.get_spec(c))[:2]) for c in ["D3","D4","D7","D8","D10","D15"]}
orig = D.finish
def keep_dups(df, target, log):
    df = df.dropna(subset=[target])
    return df.drop(columns=target).astype(float).reset_index(drop=True), df[target].astype(int).reset_index(drop=True)
D.finish = keep_dups
out = []
for c in ["D3","D8","D10"]:
    out.append((c, "duplicates kept", clean[c], acc(*D.load_prepared(D.get_spec(c))[:2])))
D.finish = orig
raw = D.load_raw(D.get_spec("D4"))
out.append(("D4", "`time` kept", clean["D4"], acc(raw.drop(columns="DEATH_EVENT"), raw["DEATH_EVENT"])))
raw = D.load_raw(D.get_spec("D7"))
y = (raw["Cancer"].astype(str).str.strip().str.lower() == "y").astype(int)
out.append(("D7", "all columns kept", clean["D7"], acc(encode(raw.drop(columns="Cancer")), y)))
raw = D.load_raw(D.get_spec("D15"))
y = pd.Series(pd.factorize(raw["dx"])[0])
out.append(("D15", "all 6 columns, 7 classes, one row per image", clean["D15"], acc(encode(raw.drop(columns="dx")), y)))
for r in out:
    print(f"{r[0]:4s} {r[1]:45s} ours cleaned {r[2]:5.1f}  ->  put back {r[3]:5.1f}")
