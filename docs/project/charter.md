# Project charter — Ensemble learning for disease prediction (TDSP)

**Course project:** AML Project 2, Ensemble Learning – Classification
**Reference article:** Mahajan, P., Uddin, S., Hajati, F., Moni, M. A., & Gide, E. (2024). *A comparative evaluation of machine learning ensemble approaches for disease prediction using multiple datasets.* Health and Technology, 14(3), 597–613. https://doi.org/10.1007/s12553-024-00835-w
**Methodology:** Team Data Science Process (TDSP): Business Understanding → Data Acquisition & Understanding → Modeling → Deployment → Customer Acceptance.

## 1. Business background

Chronic and acute diseases (diabetes, cardiovascular, liver and kidney disorders, skin cancers) are major challenges for healthcare systems. Early detection improves outcomes, reduces complications and supports timely intervention. Medical datasets with laboratory results, vital signs, history and lifestyle information make data-driven prediction possible, but its performance depends on the characteristics of the dataset and on the learning technique.

Ensemble methods (Bagging, Random Forest, Boosting, AdaBoost, XGBoost, Stacking) combine several models to improve predictive performance. Identifying which one performs best under different medical data conditions is still hard: published studies use different datasets, protocols and metrics, so their results cannot be compared.

### Stakeholders

| Stakeholder | Interest |
|---|---|
| Researchers | Comparative evidence about ensemble learning performance |
| Data scientists | Guidance for selecting a prediction technique for a new medical dataset |
| Healthcare professionals | Indirect benefit: more reliable disease-prediction research |
| Healthcare institutions | Future decision-support systems built on sound comparisons |

## 2. Problem statement

There is no universally optimal ensemble technique for disease prediction. Performance may vary with dataset size, class imbalance, feature characteristics and disease type, and differences in protocols make it hard to tell whether observed differences are statistically significant and consistent across datasets.

> **Central research question.** Which ensemble learning technique provides the most reliable disease prediction performance across different medical datasets, and how do dataset characteristics influence the effectiveness of each technique?

## 3. Objectives

### Business objectives (from `Ensemble_learning.ipynb`)

| ID | Business objective | Why it matters | Success criterion |
|---|---|---|---|
| **BO1** | Establish a systematic comparison of ensemble learning techniques for disease prediction | Objective basis to compare their effectiveness | All six methods (+ 2 references) evaluated under identical conditions on all 16 datasets |
| **BO2** | Investigate the ability of the techniques to identify positive cases while minimising missed diagnoses | Suitability for medical prediction | Recall and precision-based metrics for every method and dataset; decision-threshold analysis |
| **BO3** | Analyse how dataset characteristics influence the predictive performance | Explains why a technique works better under some conditions | Relationship between performance and size, imbalance, feature count documented |
| **BO4** *(added)* | Automate and make reproducible the whole experimental pipeline, and handle missing data better | 16 datasets × 8 models × 2 imputations are run, re-run and audited without manual steps | One-click n8n workflows; an ANN-based imputation compared with the median baseline |

### Data science objectives

| Business objective | Data science objective | Technique | Metrics |
|---|---|---|---|
| BO1 | **DS1**: train and evaluate Bagging, Random Forest, Gradient Boosting, AdaBoost, XGBoost and Stacking on the 16 datasets | Binary classification, stratified 80/20 split, GridSearchCV (5 stratified folds, F1), 5-fold CV of the tuned model | F1, ROC-AUC, accuracy; mean ranks, Friedman + Nemenyi tests |
| BO2 | **DS2**: evaluate sensitivity and precision under class imbalance | Stratification, imbalance-aware metrics, threshold tuned out-of-fold for 90 % recall | Recall, precision, AUPRC, confusion matrix |
| BO3 | **DS3**: relate dataset characteristics to performance | Spearman correlation of size, features, imbalance, missingness with best score, spread and ensemble gain | Rankings, correlations |
| BO4 | **DS4**: compare median imputation with a neural-network (MLP) imputation, fitted on training folds only | MICE with an MLP regressor per incomplete feature, inside the model pipeline | Paired Wilcoxon on CV F1 / ROC-AUC; normalised RMSE on hidden values |

**Leakage rule.** Everything learned from data (imputation, scaling, hyperparameters, decision threshold) is fitted on training data only, never before the split. Columns that are only known after the outcome, or whose presence reveals the label, are removed (automated leakage audit, `validate.py`).

### Research questions and traceability

| ID | Research question | BO | DS | Answered by |
|---|---|---|---|---|
| **RQ1** | Which ensemble technique achieves the best overall predictive performance across the 16 datasets? | BO1 | DS1 | `analysis.rq1` — report §RQ1 |
| **RQ2** | Which techniques give the best balance between recall and precision when predicting disease cases? | BO2 | DS2 | `analysis.rq2` — report §RQ2 |
| **RQ3** | How do dataset characteristics (size, imbalance, feature count) influence ensemble performance? | BO3 | DS3 | `analysis.rq3` — report §RQ3 |
| **RQ4** | Does an ANN-based imputation of missing values improve on the median imputation of the group protocol? | BO4 | DS4 | `analysis.rq4` — report §RQ4 |

## 4. Scope

- **In scope:** the 16 datasets of the article (heart D1–D4, liver D5–D7, diabetes D8–D11, kidney D12–D14, skin D15–D16), tabular features only; binary prediction (1 = disease) with the group's common protocol v1.0; median vs ANN imputation; automation with n8n; a REST API.
- **Out of scope:** the HAM10000 images (D15 uses metadata only), deep learning classifiers, clinical deployment.
- **Multiclass datasets:** D15 (7 lesion types) and D16 (6 diseases) are binarised with clinically meaningful rules (malignant vs benign; psoriasis vs others), documented in the data dictionary.

## 5. Team and roles (TDSP)

| TDSP role | Responsibility in this project |
|---|---|
| Group / project lead | Common protocol (`BLOC COMMUN`), group decisions, final report and presentation |
| Data scientists (members) | Per-disease notebooks (e.g. diabetes D8/D10/D11, kidney & skin D13/D15/D16) using the common protocol |
| Data engineer / solution architect | 16-dataset pipeline, data validation, ANN imputation, n8n automation, REST API (this repository's `tdsp-all-datasets` branch) |

## 6. Plan (TDSP lifecycle)

| TDSP stage | Work | Artefact |
|---|---|---|
| Business Understanding | Objectives, research questions, success criteria | `docs/project/charter.md` (this document) |
| Data Acquisition & Understanding | Registry and cleaning of the 16 datasets, validation, leakage audit | `src/tdsp_ensemble/datasets.py`, `validate.py`, `docs/data_report/` — n8n workflow 1 |
| Modeling | Common protocol, ANN imputer, 27 runs (16 median + 11 ANN) | `protocol.py`, `imputers.py`, `train.py` — n8n workflow 2 |
| Deployment | Pipeline exposed as a REST API, orchestrated by n8n in Docker | `api.py`, `Dockerfile`, `docker-compose.yml`, `n8n/workflows/` |
| Customer Acceptance | Cross-dataset statistics, report, exit report | `analysis.py`, `docs/model/model_report.md`, `docs/project/exit_report.md` — n8n workflow 3 |

## 7. Success criteria

| Type | Criterion |
|---|---|
| Business | A missed patient (false negative) is the costliest error: **recall has priority**, F1 is the balance metric |
| Business | The recommended technique must remain explainable to clinicians |
| Data science | Differences between techniques are claimed only when statistically supported (Friedman + Nemenyi over datasets, Wilcoxon for paired comparisons) |
| Data science | Results are robust (hold-out test **and** 5-fold CV) and reproducible (fixed seeds, pinned library versions, one command / one workflow) |
| Data science | The protocol is identical to the group's, so the results merge with the members' notebooks |

## 8. Risks

| Risk | Mitigation |
|---|---|
| Duplicates (heart3: 70 %, diabetes1: 52 %, diabetes3: 65 %, skin1: several images per lesion) inflate scores | Exact duplicates removed before the split; skin1 reduced to one row per lesion |
| Target leakage (skin1 `dx_type`, heart4 `time`, liver3 HCC-only columns) | Columns removed; automated leakage audit in workflow 1 |
| Hidden missing values (zeros in heart1 / diabetes2, mean placeholders in kidney2, invalid codes in heart3) | Converted to NaN and imputed inside the pipeline |
| Questionable targets (liver1 `selector`, liver3 HCC vs ICC, binarised skin datasets) | Kept for comparability with the article, flagged in the data dictionary and discussed |
| Small test sets (90–450 rows) make single-split scores noisy | Conclusions drawn from CV means and rank-based tests over 16 datasets |
