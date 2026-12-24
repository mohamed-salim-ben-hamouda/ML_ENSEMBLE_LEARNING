import re, sys, pandas as pd, numpy as np
lines = open(sys.argv[1], encoding="utf-8", errors="replace").read().splitlines()
def table(n):
    a = next(i for i,l in enumerate(lines) if l.startswith(f"Table{n}") and "ensemble classifiers" in l)
    rows = []
    for l in lines[a+1:]:
        if l.startswith("Best count") or l.startswith(f"Table{n+1}"): break
        v = re.findall(r"(\d+)%", l)
        if len(v) == 15: rows.append([int(x) for x in v])
    return rows
# article column -> our model name
cols = {"Bagging":0, "RandomForest":3, "GradientBoosting":6, "AdaBoost":7, "XGBoost":9, "Stacking":12}
res = pd.read_csv(sys.argv[2]); res = res[res.imputation=="median"]
print(res.columns.tolist())
idc = "dataset_id" if "dataset_id" in res else "dataset"
mc = "model"
res["art"] = res[idc].str.extract(r"(D\d+)$")
for tno, metric in [(3,"test_accuracy"), (9,"test_f1")]:
    rows = table(tno); print(f"\n=== Table {tno} vs our {metric}: {len(rows)} dataset rows parsed")
    assert len(rows) == 16
    art = pd.DataFrame([[r[i] for i in cols.values()] for r in rows], index=[f"D{i}" for i in range(1,17)], columns=list(cols))
    ours = res.pivot_table(index="art", columns=mc, values=metric).reindex(art.index)[list(cols)]*100
    d = ours - art
    t = pd.DataFrame({"article_best": art.max(axis=1), "our_best": ours.max(axis=1).round(0), "article_mean6": art.mean(axis=1).round(0), "our_mean6": ours.mean(axis=1).round(0), "mean_gap": d.mean(axis=1).round(0), "cells_within_5pts": (d.abs()<=5).sum(axis=1)})
    print(t.to_string())
    print("cells within 2 pts:", int((d.abs()<=2).sum().sum()), "/96; within 5 pts:", int((d.abs()<=5).sum().sum()), "/96; mean gap", round(d.values.mean(),1), "; our higher by >5:", int((d>5).sum().sum()), "; lower by >5:", int((d<-5).sum().sum()))
    print("mean per model article:", art.mean().round(1).to_dict()); print("mean per model ours:", ours.mean().round(1).to_dict())
    best_a = art.eq(art.max(axis=1), axis=0).sum(); best_o = ours.round(0).eq(ours.round(0).max(axis=1), axis=0).sum()
    print("best-count among these 6 (ties count) article:", best_a.to_dict()); print("best-count ours:", best_o.to_dict())
