# Session notes (handoff), 24 December 2026

What was decided or found in conversation and is not recorded elsewhere in the repository.
Start here, then [`README.md`](../../README.md), [`charter.md`](charter.md) and [`exit_report.md`](exit_report.md).

## Where the project stands

| Branch | Content | State |
|---|---|---|
| `mlflow-n8n-site` | **current work**: heart3 fix (commit e1c48f7), then MLflow, site, extra checks, kidney1 fix | pushed on 24 December 2026 |
| `tdsp-all-datasets` | 16 datasets, TDSP, n8n automation, ANN imputation (commit 37f16e9) | pushed |
| `kidney(2)-skin(1,2)` | `Kidney_Skin_CRISP_DM.ipynb` for D13, D15, D16 (commit ba79db7) | pushed |
| `diabetes(1,3,4)` | Khansa's CRISP-DM notebook | on the remote |

Decisions taken: TDSP (not CRISP-DM) for the 16-dataset work; compare median and ANN imputation; three n8n
workflows (validation, orchestration, report); no email notification; the group agreed to the 16-dataset scope.

**24 December 2026: heart3 label corrected.** The raw Kaggle label is inverted (1 = healthy). `prep_heart3` now
flips it, a test compares heart1 and heart3 with UCI Cleveland, D3 was re-run and the results, model report, data
dictionary and exit report were updated.

**24 December 2026: added on `mlflow-n8n-site`.**

- **Site** (`site/`, served at http://localhost:8000): 7 steps from cleaning to the decision, live through n8n
  workflow 04 or from 6 recordings. `site/index.html` also opens without Docker. Record again with
  `python -m tdsp_ensemble export-replay` after any change in `flow.py` or `decision.py`.
- **MLflow** (http://localhost:5000, container `tdsp-mlflow`): 243 runs and 16 registered models, one version each,
  alias `challenger`. No `champion` exists until a person approves a model on the site.
- **From the two other team projects**: Shapley values, nested CV, SMOTE test, article comparison, impossible sodium
  and potassium values of kidney1. See *Extra checks* and *Credits* in the exit report.
- **Stacking on skin1 can move by about 0.01** between computers (ties in KNN); explained in the exit report. If
  `save-models skin1` shows a gap above 0, run it again.

## Restarting

```
docker compose up -d --build        # Docker Desktop must be open; --build is needed after any code change
```

Site, API and report: http://localhost:8000 (container `tdsp-ml-api`), n8n: http://localhost:5678 (`tdsp-n8n`),
MLflow: http://localhost:5000 (`tdsp-mlflow`).

- Git Bash: prefix `MSYS_NO_PATHCONV=1` when importing the workflows.
- `n8n execute` from the command line needs `-e N8N_RUNNERS_BROKER_PORT=5680`.
- After importing workflow 04 again: `n8n publish:workflow --id=TdspLiveRun00001`, then restart `tdsp-n8n`.
- If MLflow is empty: `docker exec tdsp-ml-api python -m tdsp_ensemble log-models`.
- XGBoost on kidney3 differs slightly between Docker and Windows (CV F1 0.845 vs 0.850).

## Comparison with the article (summary in the exit report, details here)

Source: published open-access PDF in the University of New England repository,
https://rune.une.edu.au/entities/publication/6783836e-7373-45a7-ab1f-156acf2fbcb4 (Tables 2 to 11).

Our benchmark does **not** match the article's. Test accuracy, six shared techniques (Bagging, Random Forest,
Gradient Boosting, AdaBoost, XGBoost, Stacking) on 16 datasets: 28 of 96 scores within 2 points, 53 within
5 points, ours more than 5 points lower in 39 and higher in 4; mean gap -6.2 points.
(Computed before the heart3 label fix. Only the D3 scores changed since; re-run `compare.py` to refresh the counts.)

Best accuracy among the six, article / ours:

| Close | | Large gap | |
|---|---|---|---|
| D1 | 95 / 91 | D3 | 99 / 82 |
| D2 | 89 / 92 | D4 | 99 / 73 |
| D8 | 98 / 94 | D5 | 82 / 74 |
| D9 | 77 / 77 | D6 | 80 / 73 |
| D11 | 72 / 69 | D7 | 100 / 74 |
| D12 | 100 / 100 | D10 | 97 / 83 |
| D13 | 100 / 100 | D14 | 100 / 72 |
| D16 | 96 / 100 | D15 | 100 / 86 |

The article does not mention removing duplicates or leaking columns. Putting them back (one random forest,
80/20 split, seed 42; a quick check, not the full protocol):

| Dataset | Cleaned → put back | Reading |
|---|---|---|
| D3, duplicates | 79 → 96 | explains most of the gap (79 → 100 before the label fix, on a different random split) |
| D7, all columns | 76 → 100 | explains the gap |
| D8, duplicates | 96 → 99 | explains the small gap |
| D10, duplicates | 83 → 96 | can explain it |
| D4, `time` column | 75 → 80 | does not explain 99 |

- **D15:** 99.9 % only when the image and lesion IDs are numbered in file order (the file is grouped by
  diagnosis); 79.6 % numbered alphabetically. That the authors did this is a hypothesis. Our target differs
  (2 classes, not 7).
- **D4, D14:** unexplained. **D5, D6:** not tested.
- **Ranking:** the article puts stacking first (classical stacking best on 9 of 16 datasets); in ours Random
  Forest has the best mean rank and stacking does not stand out. Part of the article's lead comes from jumps such
  as D4 (classical stacking 99 %, bagging and boosting 77 % or below).
- **F1 is not comparable** on D5 and D6 (the article's positive class is the other one) or D15 and D16
  (multiclass in the article).
- The article uses GridSearchCV with 5 folds, selects on accuracy and gives no split ratio.

Scripts: [`article_comparison/`](article_comparison). `compare.py` takes the text of the PDF
(`pdftotext -raw article.pdf raw.txt`) and `results/all_results.csv`; `ablation.py` and
`ablation2.py ablation.py` need `PYTHONPATH=src`.

## Open items

1. **Choose which business objectives to add** (the user has not decided).
2. Compare `mlflow-n8n-site` with the two other team projects and decide how to merge them.
3. Final PDF report and presentation: not started.
4. Ask the professor the questions below.
5. A full review of the work ("examine our work") was requested, then interrupted; it has not been done.

### Proposed new objectives

| ID | Objective | Effort | Note |
|---|---|---|---|
| BO5 | Cheapest technique that is not significantly worse than the best | very low | recommended; `fit_time_s` already recorded |
| BO6 | Explainability: permutation importance or SHAP per disease | low to medium | done in practice (Shapley values); not yet in the charter |
| BO7 | Cost-sensitive decision threshold (false negative vs false positive) | low | recommended; the site already lets you move the limit |
| BO8 | How much duplicates and leakage inflate scores | medium | partly covered by the article comparison |
| BO9 | Probability calibration | medium | |
| BO10 | Fairness across sex and age | medium | subgroups are very small |
| BO11 | Stability across random seeds | high compute | |

Rejected: transfer between datasets of the same disease (the datasets share patients or hospitals, so the
external validation would not be real).

Each added objective needs a data science objective and a research question in the charter, a section in
`analysis.py`, and an update of the exit report.

### Questions for the professor

If time is short: 1, 2, 5, 9 and 12.

1. Is our binarisation of the skin datasets acceptable (D15 malignant vs benign; D16 psoriasis vs the rest)?
2. liver1: keep the article's target `selector` (a train/test marker according to UCI) or use `drinks`?
3. liver3: is HCC vs ICC the expected task?
4. Is removing duplicates before the split the expected practice?
5. Is TDSP accepted instead of CRISP-DM?
6. Should we also report the scores obtained with the leaking columns?
7. Is SMOTE required, or is the threshold analysis enough?
8. Should the main conclusion rest on cross-validation (significant) or on the single test set (p = 0.55)?
9. Is the ANN imputation welcome although its effect on prediction is negative?
10. Do the n8n automation and REST API count in the grade?
11. skin1: is metadata only acceptable, or are the images expected?
12. One group report, or one section per member?
13. For the week 13 validation, is the plan enough or are results expected?
14. Are Python modules acceptable, or are notebooks required?
