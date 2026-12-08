"""TDSP stage 2 - Data Acquisition & Understanding: automated data validation (n8n workflow 1).

For each of the 16 datasets:
  1. the raw file exists and is readable;
  2. the number of rows matches the article's Table 2;
  3. the target class counts match the article (order ignored, tolerance of 1 per class);
  4. the preparation succeeds: numeric X, 0/1 target, at least 10 cases per class (5-fold CV possible);
  5. quality profile after preparation (rows, features, missing %, imbalance);
  6. leakage audit: a single feature, or the mere fact that a feature is missing, should not predict the
     target almost perfectly (ROC-AUC >= 0.99 / >= 0.90). Such features are flagged for a human check.
Status: ``fail`` (1, 3 or 4 fails: the dataset cannot be used), ``warn`` (2 or 6), ``ok``.
Outputs: ``outputs/validation.json`` and ``docs/data_report/data_summary.md``.
"""
from __future__ import annotations

import json
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .config import DOCS_DIR, OUTPUTS
from .datasets import SPECS, DatasetSpec, load_prepared, load_raw

FEATURE_AUC_LIMIT = 0.99
MISSINGNESS_AUC_LIMIT = 0.90
PURE_SHARE, PURE_PURITY = 0.20, 0.995
MIN_PER_CLASS = 10


def _norm(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower().str.replace(r"\.0$", "", regex=True).where(s.notna())


def _counts_match(found, expected, tol=1) -> bool:
    return len(found) == len(expected) and all(abs(a - b) <= tol for a, b in zip(sorted(found), sorted(expected)))


def _auc(x: pd.Series, y: pd.Series) -> float:
    x = x.fillna(x.median())
    if x.nunique() < 2:
        return 0.5
    a = roc_auc_score(y, x)
    return max(a, 1 - a)


def leakage_audit(X: pd.DataFrame, y: pd.Series) -> list[dict]:
    flags = []
    for c in X.columns:
        a = _auc(X[c], y)
        if a >= FEATURE_AUC_LIMIT:
            flags.append({"feature": c, "check": "single-feature AUC", "auc": round(a, 3)})
        # one-sided leak: a frequent value of a discrete feature that only ever occurs with one class
        # (e.g. HAM10000 dx_type = follow_up -> always benign). AUC alone misses it.
        if X[c].nunique() <= 10:
            for v, grp in y.groupby(X[c]):
                share, purity = len(grp) / len(y), max(grp.mean(), 1 - grp.mean())
                if share >= PURE_SHARE and purity >= PURE_PURITY and len(grp) >= 50:
                    flags.append({"feature": c, "check": f"pure category (= {v:g}, {share:.0%} of rows)",
                                  "auc": round(float(purity), 3)})
        m = X[c].isna()
        if m.mean() >= 0.05 and (~m).sum() > 0:
            am = _auc(m.astype(float), y)
            if am >= MISSINGNESS_AUC_LIMIT:
                flags.append({"feature": c, "check": "missingness AUC", "auc": round(am, 3)})
    return flags


def validate_dataset(spec: DatasetSpec) -> dict:
    out = {"dataset_id": spec.dataset_id, "code": spec.code, "article_id": spec.article_id,
           "disease": spec.disease, "name": spec.name, "target_rule": spec.target_rule,
           "notes": spec.notes, "checks": {}, "issues": [], "status": "ok"}
    chk = out["checks"]
    # 1. file
    if not spec.path.exists():
        out.update(status="fail", issues=[f"file not found: {spec.path}"])
        return out
    try:
        raw = load_raw(spec)
    except Exception as e:  # noqa: BLE001
        out.update(status="fail", issues=[f"unreadable file: {e}"])
        return out
    # 2. rows
    chk["raw_rows"] = len(raw)
    chk["rows_match_article"] = len(raw) == spec.article_rows
    if not chk["rows_match_article"]:
        out["issues"].append(f"{len(raw)} rows, article says {spec.article_rows}")
    # 3. class counts
    t = raw[spec.target]
    if spec.article_counts is None:
        chk["target_counts"] = _norm(t).value_counts().to_dict()
        chk["counts_match_article"] = None
        out["issues_info"] = [f"multiclass in the article ({t.nunique()} classes) -> {spec.target_rule}"]
    else:
        if pd.api.types.is_numeric_dtype(t) and t.nunique() > 2:      # heart2: num 0-4
            t = (t > 0).astype(int)
        vc = _norm(t).value_counts()
        chk["target_counts"] = vc.to_dict()
        chk["counts_match_article"] = _counts_match(vc.tolist(), spec.article_counts)
        if not chk["counts_match_article"]:
            out["issues"].append(f"class counts {vc.tolist()} differ from the article {list(spec.article_counts)}")
            out["status"] = "fail"
    # 4. preparation
    try:
        X, y, log = load_prepared(spec)
    except Exception as e:  # noqa: BLE001
        out["issues"].append(f"preparation failed: {type(e).__name__}: {e}")
        out["status"] = "fail"
        return out
    chk["preparation_log"] = log
    counts = y.value_counts()
    if counts.min() < MIN_PER_CLASS or len(counts) < 2:
        out["issues"].append(f"too few cases per class for 5-fold CV: {counts.to_dict()}")
        out["status"] = "fail"
    # 5. profile
    p = float(y.mean())
    out["profile"] = {"rows": int(len(X)), "features": int(X.shape[1]), "rows_removed": int(len(raw) - len(X)),
                      "missing_pct": round(float(X.isna().mean().mean() * 100), 2),
                      "has_missing": bool(X.isna().any().any()),
                      "positive_pct": round(100 * p, 1), "imbalance_ratio": round(max(p, 1 - p) / min(p, 1 - p), 2)}
    # 6. leakage audit
    flags = leakage_audit(X, y)
    chk["leakage_flags"] = flags
    out["reviewed"] = []
    for f in flags:
        if f["feature"] in spec.reviewed:          # flagged before, checked by a human, kept on purpose
            out["reviewed"].append(f"{f['feature']} ({f['check']}): {spec.reviewed[f['feature']]}")
        else:
            out["issues"].append(f"possible leakage: {f['feature']} ({f['check']} = {f['auc']})")
    if out["status"] == "ok" and out["issues"]:
        out["status"] = "warn"
    return out


def write_markdown(results: list[dict], path) -> None:
    lines = ["# Data summary report (generated)", "",
             f"*Generated by `tdsp_ensemble validate` (n8n workflow 1) on {datetime.now():%Y-%m-%d %H:%M}.*", "",
             "| Article | Dataset | Status | Raw rows | Rows used | Features | Missing % | Positive % | "
             "Imbalance | Target rule | Issues |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        pr = r.get("profile", {})
        lines.append(f"| {r['article_id']} | `{r['dataset_id']}` {r['name']} | **{r['status']}** | "
                     f"{r['checks'].get('raw_rows', '-')} | {pr.get('rows', '-')} | {pr.get('features', '-')} | "
                     f"{pr.get('missing_pct', '-')} | {pr.get('positive_pct', '-')} | {pr.get('imbalance_ratio', '-')} | "
                     f"{r['target_rule']} | {'<br>'.join(r['issues']) or '-'} |")
    lines += ["", "## Leakage audit: flags reviewed and kept (genuine clinical signal)", ""]
    for r in results:
        for x in r.get("reviewed", []):
            lines.append(f"- **{r['dataset_id']}**: {x}")
    lines += ["", "## Preparation log per dataset", ""]
    for r in results:
        lines.append(f"- **{r['dataset_id']}**: " + "; ".join(r["checks"].get("preparation_log", [])
                                                             + r.get("notes", [])))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def validate_all() -> dict:
    results = [validate_dataset(s) for s in SPECS]
    summary = {"n_datasets": len(results),
               "ok": sum(r["status"] == "ok" for r in results),
               "warn": sum(r["status"] == "warn" for r in results),
               "fail": sum(r["status"] == "fail" for r in results),
               "with_missing_values": sum(r.get("profile", {}).get("has_missing", False) for r in results)}
    summary["all_usable"] = summary["fail"] == 0
    out = {"generated_at": datetime.now().isoformat(timespec="seconds"), "summary": summary, "datasets": results}
    (OUTPUTS / "validation.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    write_markdown(results, DOCS_DIR / "data_report" / "data_summary.md")
    return out
