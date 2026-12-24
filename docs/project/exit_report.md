# Exit report — Ensemble learning for disease prediction on 16 datasets (TDSP Customer Acceptance)

Objectives, research questions and success criteria: [`charter.md`](charter.md). Data decisions: [`../data_report/data_dictionary.md`](../data_report/data_dictionary.md). All numbers: [`../model/model_report.md`](../model/model_report.md), `results/summary.json`, `results/table_*.csv`; figures in the HTML report (`http://localhost:8000/report` or `outputs/reports/report.html`).

**What was run.** 16 datasets × 8 models with the group protocol v1.0 (median imputation), plus the 11 datasets that have missing values with the ANN imputer: **27 runs, 216 tuned models**, 31 minutes on a 12-core laptop. Everything is triggered by three n8n workflows (validation → experiments → analysis) calling the Python API in Docker; all three were executed end to end in n8n. Later additions: nested cross-validation, a SMOTE test, Shapley values, MLflow and an interactive site driven by a fourth workflow (sections *Extra checks* and *Deployment*).

**Consistency check with the group.** The diabetes datasets give the same CV F1 as the member notebook that uses the same protocol (D8 Random Forest 0.953, D10 Gradient Boosting 0.718), which confirms the shared protocol is reproduced faithfully.

**Correction (24 December 2026).** The label of heart3 (D3) was inverted in the first version of this report: in the Kaggle file `target = 1` means *healthy*. The 302 patients it shares with UCI Cleveland (heart2) all carry the opposite label. The label is now flipped, D3 was re-run (median and ANN) and every number below is updated. The other 15 datasets are unchanged. Three statements changed: the features vs ensemble gain correlation (RQ3) and the ROC-AUC loss of the ANN imputer (RQ4) are no longer significant, and the ensembles' advantage over the references (RQ1) moved from p = 0.16 to p = 0.052.

**Correction (24 December 2026, kidney1).** Three impossible values of D12 (sodium 4.5; potassium 39 and 47 mEq/L) are now treated as missing. Only D12 was re-run. No ranking changes; the RQ4 numbers below are updated.

## Key findings

| RQ | Answer in one sentence |
|---|---|
| RQ1 | **Random Forest** has the best mean rank (CV F1 2.97, CV ROC-AUC 2.97), but it is **not significantly better** than Stacking, XGBoost, logistic regression, Gradient Boosting, AdaBoost or Bagging; only the single decision tree is significantly worse. The best ensemble is ahead of the best reference on 10 / 16 datasets (+0.018 F1), just short of significance (p = 0.052), and no single ensemble is significantly better than a tuned logistic regression. **Its first place is fragile:** with nested cross-validation it falls to a tie for 3rd, behind XGBoost and logistic regression. |
| RQ2 | Recall differs little between techniques (mean CV recall 0.73–0.77). Gradient Boosting has the highest CV recall and Random Forest misses the fewest patients on the test sets. **The decision threshold matters far more than the technique**: a threshold tuned for 90 % recall cuts the missed cases on the test sets from 328 to 69 (−79 %), at the cost of 912 false alarms instead of 155. |
| RQ3 | **What the features contain matters more than how many rows there are.** Datasets with rich clinical panels (many features per row) score highest (rows per feature vs best F1: ρ = −0.53, p = 0.034); size and imbalance show no significant effect. The gain of ensembles over the references tends to shrink with more features, but not significantly (ρ = −0.43, p = 0.10). |
| RQ4 | The ANN imputer **reconstructs missing values better** than the median (error lower on 10 / 11 datasets, p = 0.002) but **does not improve prediction**: CV F1 −0.001 (p = 0.55), ROC-AUC −0.003 (p = 0.13), for 2–11× the compute. |

## RQ1 — Which technique performs best?

Mean ranks over the 16 datasets (1 = best), cross-validation:

| Model | CV F1 | CV ROC-AUC | CV AUPRC | Mean over 6 metrics |
|---|---|---|---|---|
| **Random Forest** | **2.97** | **2.97** | **3.16** | **2.98** |
| Stacking | 3.81 | 3.66 | 3.28 | 3.75 |
| Logistic regression (ref.) | 4.06 | 3.41 | 3.34 | 3.89 |
| XGBoost | 3.84 | 3.84 | 3.72 | 3.94 |
| Gradient Boosting | 4.28 | 4.09 | 4.31 | 4.20 |
| AdaBoost | 4.31 | 4.44 | 4.47 | 4.25 |
| Bagging | 5.44 | 5.72 | 5.91 | 5.59 |
| Decision tree (ref.) | 7.28 | 7.88 | 7.81 | 7.40 |

- **The differences are real overall** (Friedman: CV F1 χ² = 32.6, p = 3.2·10⁻⁵; ROC-AUC p = 2.6·10⁻⁸; AUPRC p = 1.4·10⁻⁸), but the Nemenyi critical difference (CD = 2.62 ranks for 8 models and 16 datasets) separates only the **single decision tree**, which is significantly worse than every model except Bagging. Random Forest, XGBoost, logistic regression, Stacking, Gradient Boosting, AdaBoost and Bagging form one group.
- **On the single test split, no difference is significant** (Friedman on test F1: p = 0.43). With 18 to 1 494 test rows, one split is too noisy to rank techniques — a reason to trust cross-validation, and a warning about single-split comparisons in the literature.
- **Ensembles vs references:** the best ensemble beats the best reference on 10 datasets, ties on 1 and loses on 5 (mean +0.018 CV F1, median +0.007, Wilcoxon p = 0.052). This comparison takes the best of 6 ensembles against the best of 2 references, which favours the ensembles. Paired with logistic regression, no ensemble is significantly different (all p ≥ 0.17); the decision tree loses on 14 / 16 datasets (p = 0.016). Ensembles clearly fix the instability of a single tree, but they rarely beat a well-regularised linear model.
- **Families** (best model of each family per dataset): Boosting 2.16, Bagging 2.41, Reference 2.69, Stacking 2.75.
- **Per disease** (mean CV F1): kidney → XGBoost (0.942); heart → Random Forest (0.767); liver → AdaBoost (0.785); diabetes and skin → logistic regression (0.753, 0.645).
- **Compared with the article**, which ranked stacking first overall: Stacking is 2nd here, not significantly different from the other ensembles, and last as a family (the only family with a single ensemble). Plausible reasons why it does not lead: duplicates and leaking columns were removed (inflated scores favour flexible models), the skin targets are binarised, and the group protocol tunes only the meta-learner of the Stacking model, not its base learners.

## RQ2 — Recall vs precision

| Model | Mean CV recall | Mean CV precision | \|R − P\| | Missed cases (test, total) | False alarms (test, total) |
|---|---|---|---|---|---|
| Gradient Boosting | **0.766** | 0.797 | 0.077 | 333 | 163 |
| XGBoost | 0.763 | 0.805 | 0.070 | 341 | 161 |
| AdaBoost | 0.761 | 0.798 | 0.079 | 362 | **140** |
| Random Forest | 0.760 | **0.812** | 0.089 | **331** | 173 |
| Stacking | 0.757 | 0.801 | 0.107 | 342 | 157 |
| Bagging | 0.750 | 0.786 | **0.060** | 337 | 166 |
| Logistic regression | 0.742 | 0.808 | 0.096 | 343 | 146 |
| Decision tree | 0.726 | 0.764 | 0.080 | 342 | 202 |

- The boosting models and Random Forest have the highest sensitivity; Bagging is the most balanced; AdaBoost raises the fewest false alarms but misses the most patients. The spread between techniques (331 to 362 missed cases out of 944 test positives) is small.
- **Decision threshold** (model with the best CV F1 on each dataset; threshold chosen out-of-fold on the training set to reach 90 % recall, then applied once to the test set): lowered on 10 / 16 datasets; missed cases 328 → 69, false alarms 155 → 912. Most of it is skin1 (missed cancers 189 → 16, false alarms 31 → 649: half of the benign lesions would be referred).
- On **heart4** the only way to reach 90 % recall is to flag every patient (threshold 0): the model has no useful high-sensitivity operating point for death prediction without the leaking `time` variable.
- **Answer:** among ensembles, Gradient Boosting, XGBoost and Random Forest give the best recall/precision balance, but for screening the threshold should be chosen for the clinical cost of a missed case — that choice changes the number of missed patients about eight times more than the choice of ensemble.

## RQ3 — Influence of the dataset characteristics

Spearman correlations over the 16 datasets (significant ones in bold):

| Characteristic | Best CV F1 | Best CV ROC-AUC | Ensemble gain | F1 lift over "always positive" |
|---|---|---|---|---|
| log10(rows) | −0.16 | −0.21 | −0.38 | −0.38 |
| features | 0.34 | **0.53** (p = 0.04) | −0.43 (p = 0.10) | **0.54** (p = 0.03) |
| rows per feature | **−0.53** (p = 0.03) | **−0.53** (p = 0.03) | −0.25 | **−0.66** (p = 0.005) |
| imbalance ratio | −0.12 | −0.16 | −0.09 | −0.16 |
| missing % | 0.07 | 0.24 | −0.22 | 0.21 |

- **Information content dominates.** The best-predicted datasets are compact clinical panels with many informative features (kidney1 24 features, skin2 34: F1 ≈ 1.0). The largest dataset (skin1, 7 470 lesions) is the worst (F1 0.29): metadata (age, sex, body site) carry little information about malignancy, however many rows there are.
- **Ensemble gain tends to shrink with the number of features**, but the trend is not significant (ρ = −0.43, p = 0.10). With more features the regularised logistic regression ranks better (ρ = −0.53) and Gradient Boosting ranks worse (ρ = +0.52); no other model-level correlation is significant. These model-level correlations are indicative only (16 points, not corrected for multiple testing).
- **F1 can hide a trivial model.** On liver2 the best CV F1 (0.832) equals the F1 of predicting "disease" for everyone (71 % positives); liver3 (+0.03) and skin1 (+0.02) are barely above it. Their ROC-AUC (0.73, 0.81, 0.82) shows some signal, but at the 0.5 threshold the F1-tuned models drift towards the majority class. Reporting the trivial baseline is necessary when positives are the majority.
- Removing duplicates (up to 70 % of the rows) is not correlated with performance once done; it matters because *not* doing it would inflate the scores.

## RQ4 — ANN vs median imputation

| | Median | ANN (MLP-MICE) |
|---|---|---|
| Normalised RMSE on hidden values (11 datasets) | 0.998 | **0.903** — lower on 10 / 11, Wilcoxon p = 0.002 |
| Accuracy on hidden discrete values (10 datasets) | | higher on 6, lower on 3, tied on 1 — e.g. heart2 0.64 → 0.85, heart1 0.71 → 0.86, liver3 0.58 → 0.70 |
| CV F1 (88 dataset × model pairs) | | −0.001: better on 31, tied 26, worse 31 (p = 0.55) |
| CV ROC-AUC | | −0.003, better on 24, tied 28, worse 36 (p = 0.13) |
| Compute | 1× | 2–11× (skin1: 72 s → 662 s; kidney1: 26 s → 233 s) |

Why better reconstruction does not mean better prediction:
1. **Little missing data** on most datasets (≤ 2.5 % of cells on 8 of the 11), so imputation touches few predictions.
2. **Informative missingness.** Where many values are missing (kidney1, kidney2), *the fact of being missing* is itself predictive (89 % of the kidney2 rows whose values were hidden are CKD patients). The median leaves a recognisable constant that trees exploit; the ANN replaces it with plausible values and erases that signal. The loss on liver3 (−0.011 F1, −0.025 AUC) fits the same explanation.
3. **Variance.** The MLP is refitted in every training fold on 200–700 rows; it adds noise to the features of small datasets, while tree ensembles are already robust to crude imputation.

**Recommendation:** keep the median imputation of the group protocol (simpler, cheaper, at least as good). If imputation is revisited, add *missing-value indicator* features rather than a more accurate imputer.

## Extra checks

These four checks were added after comparing this work with the two other projects of our team (see *Credits*). Tables: `results/table_nested.csv`, `table_smote_*.csv`, `table_explainability.csv`, `table_article.csv`.

### Nested cross-validation: is the ranking reliable?

The group protocol tunes and scores each model on the same 5 folds, which is slightly optimistic. Nested CV repeats the grid search inside each of 5 outer training parts, so every patient is scored by a model that never saw them (all 16 datasets, 8 models, full data).

| Model | CV F1 | Nested CV F1 | Mean rank, CV | Mean rank, nested |
|---|---|---|---|---|
| XGBoost | 0.774 | **0.769** | 3.84 | **3.47** |
| Logistic regression (ref.) | 0.763 | 0.765 | 4.06 | 3.66 |
| Random Forest | **0.776** | 0.764 | **2.97** | 3.78 |
| Stacking | 0.765 | 0.760 | 3.81 | 3.78 |
| AdaBoost | 0.767 | 0.764 | 4.31 | 3.81 |
| Gradient Boosting | 0.772 | 0.759 | 4.28 | 4.62 |
| Bagging | 0.760 | 0.756 | 5.44 | 5.44 |
| Decision tree (ref.) | 0.734 | 0.729 | 7.28 | 7.44 |

- **The scores hold**: the usual CV F1 is only 0.006 higher on average.
- **The winner does not**: Random Forest and Gradient Boosting lose the most (0.012 and 0.013). The two methods agree on the best model for only 6 of the 16 datasets.
- The conclusion that survives both methods is that the seven best models are equivalent and the single decision tree is worse. With nested CV the best ensemble beats the best reference on 11 / 16 datasets (+0.019, p = 0.017), but this still compares the best of 6 with the best of 2; against logistic regression alone, no ensemble is significantly different (all p ≥ 0.11).

### SMOTE: does balancing the classes help?

Tested on the 7 datasets with a ratio of at least 2 to 1, with the tuned models, synthetic patients in the training folds only, and SMOTE-NC so that no impossible category is created.

| Dataset | Rare class | F1 | Recall | Precision | ROC-AUC |
|---|---|---|---|---|---|
| skin1 (D15) | disease | **+0.227** | +0.539 | −0.114 | −0.009 |
| heart4 (D4) | disease | +0.022 | +0.085 | −0.057 | −0.008 |
| skin2 (D16) | disease | −0.003 | 0.000 | −0.007 | −0.001 |
| diabetes1 (D8) | healthy | −0.005 | −0.014 | +0.004 | +0.001 |
| diabetes3 (D10) | disease | −0.022 | +0.027 | −0.080 | −0.011 |
| liver3 (D7) | the other cancer type (ICC) | −0.039 | −0.104 | +0.030 | −0.024 |
| liver2 (D6) | healthy | −0.112 | −0.282 | +0.069 | −0.013 |

- SMOTE **pushes the model towards the rare class**. It helps when the rare class is the disease and very rare (skin1), and it **misses more patients** when the rare class is the other group (liver2, liver3).
- It does not make the models better at separating patients: ROC-AUC falls on 6 of 7 datasets. Moving the decision threshold (RQ2) reaches the same goal without inventing patients, so SMOTE is not added to the protocol. Average F1 effect: +0.010, better on 2 of 7 datasets, p = 0.58.

### Shapley values: what do the best models look at?

Average effect of a variable on the predicted risk, in points of risk, for test patients (best-CV model of each dataset; the columns of one categorical variable move together).

| Dataset | Most important variables |
|---|---|
| heart1, heart2, heart3 | ST slope, chest pain type / narrowed vessels, chest pain type, thallium scan |
| heart4 | ejection fraction, creatinine, sodium |
| diabetes1 / 2 / 3 / 4 | polyuria, polydipsia / glucose, BMI / age, regular medicine / microaneurysm counts |
| kidney1, kidney2 | haemoglobin, urine specific gravity, creatinine |
| kidney3 | calcium, urine specific gravity, urea |
| liver1 / 2 / 3 | gamma-GT, ALT / direct and total bilirubin / how the tumour was found, tumour size |
| skin1 / skin2 | age, body site / thinning of the suprapapillary epidermis, clubbing of the rete ridges |

These are clinically plausible markers, which supports the leakage audit. They show what the model uses, **not what causes the disease**. For liver3 the first variable is *how the tumour was found*: it describes the care pathway more than the patient.

### Our accuracy next to the article's

Best test accuracy among the six shared techniques, Mahajan et al. (2024), Table 3.

| | D1 | D2 | D3 | D4 | D5 | D6 | D7 | D8 | D9 | D10 | D11 | D12 | D13 | D14 | D15 | D16 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Article | 95 | 89 | 99 | 99 | 82 | 80 | 100 | 98 | 77 | 97 | 72 | 100 | 100 | 100 | 100 | 96 |
| Ours | 91 | 92 | 82 | 73 | 74 | 73 | 74 | 94 | 77 | 83 | 69 | 100 | 100 | 72 | 86 | 100 |

- The article does not mention removing duplicates or leaking columns. Putting them back (one Random Forest, a quick check) raises our accuracy from 79 to 96 on D3 (723 repeated rows), 83 to 96 on D10 (632 repeated rows), 96 to 99 on D8 and 76 to 100 on D7 (columns filled in only for one class).
- D4 and D14 remain unexplained: the leaking `time` column only takes D4 from 75 to 80. D5 and D6 were not tested.
- D15 and D16 are different tasks here (2 classes instead of 7 and 6), so their scores cannot be compared directly.

## Deployment

- **Interactive site** (`http://localhost:8000`): follows one dataset through 7 steps (clean, check, split, train, choose, explain, decide). Each of the 8 models shows its real decision steps for a patient: the path in the tree, the votes of the forest, the correction of each boosted tree, the pushes and the S-curve of the logistic regression, the five opinions of the stacking, and a 2D map of the risk. Tests check that every animation ends on the probability that the model really predicts.
- **n8n workflow 04** runs the steps of a live run and pauses until a person approves or rejects the model. If n8n does not answer, Python runs the same steps.
- **MLflow** keeps the settings and scores of all 216 models and one registered model per dataset. A new model is the *challenger*; it becomes the *champion* only after a human approval. The recommendation uses the cross-validated F1, never the test set.
- Six recorded runs play without Docker, from `site/index.html`.
- This is a school project: the risks shown are **not medical advice**.

## Credits

Two other projects of our team gave ideas used here, re-implemented with this protocol: `ensemble_tdsp_project` (Shapley values, nested cross-validation, comparison with the article, model tracking) and `ML_ENSEMBLE_LEARNING` (impossible sodium and potassium values in kidney1, SMOTE, model tracking). Their extra models were not added, so that the results stay comparable with the group's common protocol.

## Reproducibility

- Fixed seeds, pinned library versions (`requirements.txt`), identical results between the notebooks and this pipeline (D8, D10, D13).
- **Caveat:** XGBoost builds its trees with multiple threads, and floating-point sums may differ between Windows and Linux. Re-running kidney3 in the Docker container gave identical results for 7 / 8 models; XGBoost picked another hyperparameter combination (CV F1 0.845 instead of 0.850) because several combinations are almost tied on 72 training rows. A live run of heart3 on the site shows the same effect (XGBoost 0.808 in Docker, 0.804 in the report). Results are reproducible on the same computer, with one exception: Stacking on skin1. Its 5,976 training patients have only 400 distinct profiles, so KNN (one of the models inside Stacking) often has to choose between patients at exactly the same distance, and its choice depends on the number of processors used. Training it with 1 processor instead of all of them lowers its test F1 by 0.013 (0.183 → 0.170). A shift of this size in either direction changes no ranking and no best model.

## Limitations

- 16 datasets give limited statistical power: the Nemenyi test is conservative, and the RQ3 correlations are exploratory.
- p-values around 0.05 are fragile: correcting the label of one dataset (heart3) moved three of them by a factor of 3 to 10 (0.03 → 0.10, 0.16 → 0.052, 0.009 → 0.09), and cleaning three cells of kidney1 moved the last one again (0.09 → 0.13).
- heart1, heart2 and heart3 contain the same Cleveland patients, so they are not three independent datasets in the cross-dataset tests.
- One 80/20 split with one seed; small grids (common protocol); Stacking base learners not tuned; no probability calibration.
- Targets that differ from the article for comparability or validity reasons: binarised skin datasets, liver1 `selector` (a split indicator), liver3 HCC vs ICC; leakage removals (skin1 `dx_type`, heart4 `time`, liver3 HCC-only columns) lower some scores compared with the literature, deliberately.
- skin1 uses metadata only; the dermoscopic images carry the diagnostic information.
- The ANN imputer architecture was chosen on training data of 5 datasets (target scaling was essential), not tuned per dataset.

## Next steps

1. Missing-value indicators and probability calibration (`CalibratedClassifierCV`) in the common protocol.
2. Nested CV repeated with several seeds, to measure how stable the ranking is.
3. A CNN on the HAM10000 images, stacked with the metadata model.
4. Show clinicians the site and ask which decision limit they would accept for each disease.

## Acceptance

| Success criterion (charter §7) | Status |
|---|---|
| 6 ensemble methods + 2 references, identical protocol, 16 datasets | ✅ 16 / 16 datasets, 216 tuned models |
| Recall prioritised, threshold analysis | ✅ RQ2 |
| Differences claimed only with statistical support | ✅ Friedman, Nemenyi, Wilcoxon, Spearman |
| Robust and reproducible (CV + test, seeds, pinned versions, one-click workflows) | ✅ with the XGBoost cross-platform caveat; the ranking of the 7 best models is not stable (nested CV) |
| Mergeable with the group's results | ✅ `results/all_results.csv` in the common format (+ extra columns) |
| Explainability | ✅ Shapley values for the best model of the 16 datasets; decision steps of the 8 models on the site |
