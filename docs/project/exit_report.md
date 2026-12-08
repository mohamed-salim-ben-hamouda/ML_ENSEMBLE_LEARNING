# Exit report — Ensemble learning for disease prediction on 16 datasets (TDSP Customer Acceptance)

Objectives, research questions and success criteria: [`charter.md`](charter.md). Data decisions: [`../data_report/data_dictionary.md`](../data_report/data_dictionary.md). All numbers: [`../model/model_report.md`](../model/model_report.md), `results/summary.json`, `results/table_*.csv`; figures in the HTML report (`http://localhost:8000/report` or `outputs/reports/report.html`).

**What was run.** 16 datasets × 8 models with the group protocol v1.0 (median imputation), plus the 11 datasets that have missing values with the ANN imputer: **27 runs, 216 tuned models**, 31 minutes on a 12-core laptop. Everything is triggered by three n8n workflows (validation → experiments → analysis) calling the Python API in Docker; all three were executed end to end in n8n.

**Consistency check with the group.** The diabetes datasets give the same CV F1 as the member notebook that uses the same protocol (D8 Random Forest 0.953, D10 Gradient Boosting 0.718), which confirms the shared protocol is reproduced faithfully.

## Key findings

| RQ | Answer in one sentence |
|---|---|
| RQ1 | **Random Forest** has the best mean rank (CV F1 3.09, CV ROC-AUC 2.97), but it is **not significantly better** than XGBoost, logistic regression, Stacking, Gradient Boosting, AdaBoost or Bagging; only the single decision tree is significantly worse. Ensembles do not beat a tuned logistic regression significantly (best ensemble ahead on 9 / 16 datasets, +0.016 F1, p = 0.16). |
| RQ2 | Recall differs little between techniques (mean CV recall 0.74–0.77). Gradient Boosting, XGBoost and Random Forest detect the most cases. **The decision threshold matters far more than the technique**: a threshold tuned for 90 % recall cuts the missed cases on the test sets from 327 to 70 (−79 %), at the cost of 909 false alarms instead of 153. |
| RQ3 | **What the features contain matters more than how many rows there are.** Datasets with rich clinical panels (many features per row) score highest (rows per feature vs best F1: ρ = −0.61, p = 0.013); size and imbalance show no significant effect. The more features, the smaller the gain of ensembles over the references (ρ = −0.55, p = 0.03). |
| RQ4 | The ANN imputer **reconstructs missing values better** than the median (error lower on 10 / 11 datasets, p = 0.002) but **does not improve prediction**: CV F1 −0.001 (p = 0.17), ROC-AUC −0.0035 (p = 0.009), for 2–11× the compute. |

## RQ1 — Which technique performs best?

Mean ranks over the 16 datasets (1 = best), cross-validation:

| Model | CV F1 | CV ROC-AUC | CV AUPRC | Mean over 6 metrics |
|---|---|---|---|---|
| **Random Forest** | **3.09** | **2.97** | 3.22 | **3.06** |
| Logistic regression (ref.) | 3.88 | 3.16 | **3.09** | 3.65 |
| XGBoost | 3.66 | 3.66 | 3.53 | 3.76 |
| Stacking | 3.94 | 3.66 | 3.22 | 3.81 |
| Gradient Boosting | 4.22 | 4.22 | 4.38 | 4.24 |
| AdaBoost | 4.38 | 4.69 | 4.78 | 4.38 |
| Bagging | 5.56 | 5.78 | 5.97 | 5.67 |
| Decision tree (ref.) | 7.28 | 7.88 | 7.81 | 7.44 |

- **The differences are real overall** (Friedman: CV F1 χ² = 33.1, p = 2.5·10⁻⁵; ROC-AUC p = 7.5·10⁻⁹; AUPRC p = 3.2·10⁻⁹), but the Nemenyi critical difference (CD = 2.62 ranks for 8 models and 16 datasets) separates only the **single decision tree**, which is significantly worse than every model except Bagging. Random Forest, XGBoost, logistic regression, Stacking, Gradient Boosting, AdaBoost and Bagging form one group.
- **On the single test split, no difference is significant** (Friedman on test F1: p = 0.55). With 18 to 1 494 test rows, one split is too noisy to rank techniques — a reason to trust cross-validation, and a warning about single-split comparisons in the literature.
- **Ensembles vs references:** the best ensemble beats the best reference on 9 datasets, ties on 1 and loses on 6 (mean +0.016 CV F1, median +0.004, Wilcoxon p = 0.16). Paired with logistic regression, no ensemble is significantly different (all p ≥ 0.33); the decision tree loses on 14 / 16 datasets (p = 0.016). Ensembles clearly fix the instability of a single tree, but they rarely beat a well-regularised linear model.
- **Families** (best model of each family per dataset): Boosting 2.22, Bagging 2.47, Reference 2.50, Stacking 2.81.
- **Per disease** (mean CV F1): kidney → XGBoost (0.942); heart → Random Forest (0.777); liver → AdaBoost (0.785); diabetes and skin → logistic regression (0.753, 0.645).
- **Compared with the article**, which ranked stacking first overall: Stacking is 4th here and last as a family. Plausible reasons: duplicates and leaking columns were removed (inflated scores favour flexible models), the skin targets are binarised, and the group protocol tunes only the meta-learner of the Stacking model, not its base learners.

## RQ2 — Recall vs precision

| Model | Mean CV recall | Mean CV precision | \|R − P\| | Missed cases (test, total) | False alarms (test, total) |
|---|---|---|---|---|---|
| Gradient Boosting | **0.774** | 0.796 | 0.076 | 335 | 164 |
| XGBoost | 0.769 | 0.807 | 0.070 | 343 | 161 |
| Random Forest | 0.766 | **0.810** | 0.088 | **329** | 175 |
| Stacking | 0.765 | 0.798 | 0.105 | 340 | 160 |
| AdaBoost | 0.765 | 0.798 | 0.079 | 364 | **137** |
| Bagging | 0.756 | 0.786 | **0.058** | 337 | 167 |
| Logistic regression | 0.751 | 0.809 | 0.098 | 341 | 149 |
| Decision tree | 0.737 | 0.760 | 0.074 | 339 | 202 |

- The boosting models and Random Forest have the highest sensitivity; Bagging is the most balanced; AdaBoost raises the fewest false alarms but misses the most patients. The spread between techniques (329 to 364 missed cases out of 949 test positives) is small.
- **Decision threshold** (model with the best CV F1 on each dataset; threshold chosen out-of-fold on the training set to reach 90 % recall, then applied once to the test set): lowered on 9 / 16 datasets; missed cases 327 → 70, false alarms 153 → 909. Most of it is skin1 (missed cancers 189 → 16, false alarms 31 → 649: half of the benign lesions would be referred).
- On **heart4** the only way to reach 90 % recall is to flag every patient (threshold 0): the model has no useful high-sensitivity operating point for death prediction without the leaking `time` variable.
- **Answer:** among ensembles, Gradient Boosting, XGBoost and Random Forest give the best recall/precision balance, but for screening the threshold should be chosen for the clinical cost of a missed case — that choice changes the number of missed patients about ten times more than the choice of ensemble.

## RQ3 — Influence of the dataset characteristics

Spearman correlations over the 16 datasets (significant ones in bold):

| Characteristic | Best CV F1 | Best CV ROC-AUC | Ensemble gain | F1 lift over "always positive" |
|---|---|---|---|---|
| log10(rows) | −0.22 | −0.20 | −0.23 | −0.39 |
| features | 0.44 | **0.56** (p = 0.02) | **−0.55** (p = 0.03) | **0.50** (p = 0.048) |
| rows per feature | **−0.61** (p = 0.013) | **−0.53** (p = 0.03) | −0.08 | **−0.66** (p = 0.005) |
| imbalance ratio | −0.16 | −0.15 | 0.08 | −0.18 |
| missing % | 0.07 | 0.26 | −0.21 | 0.19 |

- **Information content dominates.** The best-predicted datasets are compact clinical panels with many informative features (kidney1 24 features, skin2 34: F1 ≈ 1.0). The largest dataset (skin1, 7 470 lesions) is the worst (F1 0.29): metadata (age, sex, body site) carry little information about malignancy, however many rows there are.
- **Ensemble gain shrinks with the number of features**: with many features and few rows, the regularised logistic regression is as good or better (its rank improves with feature count, ρ = −0.58), while Bagging and Gradient Boosting lose ground (ρ = +0.58, +0.51). XGBoost ranks worse on more imbalanced and more incomplete datasets (ρ = +0.53 each). These model-level correlations are indicative only (16 points, not corrected for multiple testing).
- **F1 can hide a trivial model.** On liver2 the best CV F1 (0.832) equals the F1 of predicting "disease" for everyone (71 % positives); liver3 (+0.03) and skin1 (+0.02) are barely above it. Their ROC-AUC (0.73, 0.81, 0.82) shows some signal, but at the 0.5 threshold the F1-tuned models drift towards the majority class. Reporting the trivial baseline is necessary when positives are the majority.
- Removing duplicates (up to 70 % of the rows) is not correlated with performance once done; it matters because *not* doing it would inflate the scores.

## RQ4 — ANN vs median imputation

| | Median | ANN (MLP-MICE) |
|---|---|---|
| Normalised RMSE on hidden values (11 datasets) | 1.010 | **0.914** — lower on 10 / 11, Wilcoxon p = 0.002 |
| Accuracy on hidden discrete values (10 datasets) | | higher on 7, lower on 2, tied on 1 — e.g. heart2 0.64 → 0.85, heart1 0.71 → 0.86, liver3 0.58 → 0.70 |
| CV F1 (88 dataset × model pairs) | | −0.001: better on 26, tied 28, worse 34 (p = 0.17) |
| CV ROC-AUC | | −0.0035, worse on 42 / 88 (p = 0.009) |
| Compute | 1× | 2–11× (skin1: 72 s → 662 s; kidney1: 20 s → 223 s) |

Why better reconstruction does not mean better prediction:
1. **Little missing data** on most datasets (≤ 2.5 % of cells on 8 of the 11), so imputation touches few predictions.
2. **Informative missingness.** Where many values are missing (kidney1, kidney2), *the fact of being missing* is itself predictive (89 % of the kidney2 rows whose values were hidden are CKD patients). The median leaves a recognisable constant that trees exploit; the ANN replaces it with plausible values and erases that signal. The loss on liver3 (−0.011 F1, −0.025 AUC) fits the same explanation.
3. **Variance.** The MLP is refitted in every training fold on 200–700 rows; it adds noise to the features of small datasets, while tree ensembles are already robust to crude imputation.

**Recommendation:** keep the median imputation of the group protocol (simpler, cheaper, at least as good). If imputation is revisited, add *missing-value indicator* features rather than a more accurate imputer.

## Reproducibility

- Fixed seeds, pinned library versions (`requirements.txt`), identical results between the notebooks and this pipeline (D8, D10, D13).
- **Caveat:** XGBoost builds its trees with multiple threads, and floating-point sums may differ between Windows and Linux. Re-running kidney3 in the Docker container gave identical results for 7 / 8 models; XGBoost picked another hyperparameter combination (CV F1 0.845 instead of 0.850) because several combinations are almost tied on 72 training rows. Results are exactly reproducible on the same platform.

## Limitations

- 16 datasets give limited statistical power: the Nemenyi test is conservative, and the RQ3 correlations are exploratory.
- One 80/20 split with one seed; small grids (common protocol); Stacking base learners not tuned; no probability calibration.
- Targets that differ from the article for comparability or validity reasons: binarised skin datasets, liver1 `selector` (a split indicator), liver3 HCC vs ICC; leakage removals (skin1 `dx_type`, heart4 `time`, liver3 HCC-only columns) lower some scores compared with the literature, deliberately.
- skin1 uses metadata only; the dermoscopic images carry the diagnostic information.
- The ANN imputer architecture was chosen on training data of 5 datasets (target scaling was essential), not tuned per dataset.

## Next steps

1. Missing-value indicators and probability calibration (`CalibratedClassifierCV`) in the common protocol.
2. Repeated stratified CV (several seeds) and nested CV for tighter confidence intervals.
3. A CNN on the HAM10000 images, stacked with the metadata model.
4. Deployment: serve the best model per disease through the API (n8n webhook or form), with the recall-oriented threshold.

## Acceptance

| Success criterion (charter §7) | Status |
|---|---|
| 6 ensemble methods + 2 references, identical protocol, 16 datasets | ✅ 16 / 16 datasets, 216 tuned models |
| Recall prioritised, threshold analysis | ✅ RQ2 |
| Differences claimed only with statistical support | ✅ Friedman, Nemenyi, Wilcoxon, Spearman |
| Robust and reproducible (CV + test, seeds, pinned versions, one-click workflows) | ✅ with the XGBoost cross-platform caveat |
| Mergeable with the group's results | ✅ `results/all_results.csv` in the common format (+ extra columns) |
| Explainability | ⚠️ feature importances available per notebook; not aggregated across the 16 datasets |
