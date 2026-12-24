import pandas as pd, numpy as np, runpy, sys, io, contextlib
from tdsp_ensemble import datasets as D
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path(sys.argv[1])
acc = g["acc"]; D.finish = g["orig"]
def encode(df):
    df = df.copy()
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = pd.factorize(df[c], sort=True)[0]
    return df.astype(float)
raw = D.load_raw(D.get_spec("D15")); y = pd.Series(pd.factorize(raw["dx"])[0])
print(raw.columns.tolist())
print("class changes along the file:", int((raw.dx != raw.dx.shift()).sum()), "blocks over", len(raw), "rows")
X = raw.drop(columns="dx")
print("D15 all 6 columns, IDs encoded alphabetically:", round(acc(encode(X), y), 1))
print("D15 without IDs (dx_type, age, sex, site):", round(acc(encode(X.drop(columns=['lesion_id','image_id'])), y), 1))
print("D15 majority class share:", round(100*raw.dx.value_counts(normalize=True).iloc[0], 1))
raw = D.load_raw(D.get_spec("D7")); y = (raw["Cancer"].astype(str).str.strip().str.lower()=="y").astype(int)
print("D7 all columns, encoded alphabetically:", round(acc(encode(raw.drop(columns="Cancer")), y), 1))
