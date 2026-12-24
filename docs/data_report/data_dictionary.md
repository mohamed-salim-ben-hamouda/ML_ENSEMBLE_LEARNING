# Data dictionary and preparation decisions (TDSP — Data Acquisition & Understanding)

Raw files: `DATA/raw/<disease>/<code>.csv` (downloaded from Kaggle / UCI by `Ensemble_learning.ipynb`, phase 2, and committed to freeze the version).
Preparation code: `src/tdsp_ensemble/datasets.py` (one function per dataset). Generated profile and validation: [`data_summary.md`](data_summary.md).

## Rules applied to every dataset (group protocol)

1. Labels harmonised (case, spaces, tabs, typos); codes that mean "missing" converted to NaN.
2. Rows without a target dropped.
3. **Exact duplicates dropped before the split**: otherwise a copy lands in the training set and its twin in the test set, inflating the scores. Same features with *different* labels are kept (label noise, e.g. 19 pairs in diabetes3).
4. Encoding: binary → 0/1, ordinal → ordered integers, nominal → one-hot (a missing category gives NaN in every dummy so it can be imputed).
5. Identifier and leaking columns dropped.
6. Missing values left as NaN, then imputed **inside the model pipeline** on training data only: median (group protocol) or ANN (MLP-based MICE), then standardisation.
7. No resampling (as in the article): imbalance handled with stratification, F1 / AUPRC and the threshold analysis.

## Per dataset

| ID | Code | Dataset | Target used (1 = …) | Decisions | Rows raw → used |
|---|---|---|---|---|---|
| D1 | heart1 | Heart Disease (Statlog + Cleveland + Hungary + …) | heart disease | `cholesterol`, `resting bp s`, `ST slope` = 0 → NaN (impossible values = missing code; 172 zero cholesterols); chest pain type and resting ECG one-hot; 272 duplicates dropped | 1190 → 918 |
| D2 | heart2 | Heart Disease, Cleveland (UCI) | `num > 0` (any narrowing) | `cp`, `restecg`, `thal` one-hot; `ca`, `thal` missing kept as NaN. UCI counts 139/164 vs article 165/138 (Kaggle version) | 303 → 303 |
| D3 | heart3 | Heart Disease Dataset (Kaggle) | heart disease (raw `target = 0`) | **Label flipped**: in the raw file 1 = healthy; the 302 patients shared with UCI Cleveland (heart2) all have the opposite label; `ca = 4` and `thal = 0` are invalid codes → NaN; one-hot `cp`, `restecg`, `thal`; **723 duplicates (70 %) dropped**: only 302 unique patients | 1025 → 302 |
| D4 | heart4 | Heart Failure Clinical Records | death during follow-up | **`time` dropped (leakage)**: follow-up ends when the patient dies, so it is only known after the outcome. Positive class is an outcome, not a diagnosis | 299 → 299 |
| D5 | liver1 | Liver Disorders (BUPA, UCI) | `selector == 1` | Article's target kept for comparability. **Caveat:** UCI documents `selector` as a train/test split indicator, not a diagnosis (McDermott & Forsyth, 2016). The models still reach CV ROC-AUC ≈ 0.80, so the split was not random with respect to the blood tests (e.g. collected in batches): whatever they learn, it is not a validated diagnosis | 345 → 341 |
| D6 | liver2 | Indian Liver Patient Dataset | liver patient (`Selector = 1`) | Gender → 0/1; 4 missing A/G ratios imputed in pipeline; 13 duplicates dropped | 583 → 570 |
| D7 | liver3 | COVID-19 effect on liver cancer | hepatocellular carcinoma (`Cancer = Y`) vs cholangiocarcinoma | **Every patient has a liver cancer**: the task is HCC vs ICC. 19 columns dropped: HCC-only fields (staging, etiology, cirrhosis, surveillance…) are empty for every ICC patient, so their *missingness is the label* (leakage audit AUC ≈ 1.0); treatment, survival and time-to-treatment are post-diagnosis. Kept: year (pre/pandemic), month, mode of presentation, age, gender, tumour size, performance status | 450 → 450 |
| D8 | diabetes1 | Early-stage diabetes risk prediction (UCI) | `class = Positive` | Yes/No → 1/0; **269 duplicates (52 %) dropped** | 520 → 251 |
| D9 | diabetes2 | Pima Indians Diabetes | `Outcome = 1` | Zeros in Glucose, BloodPressure, SkinThickness, Insulin, BMI → NaN (impossible values; 49 % of Insulin) | 768 → 768 |
| D10 | diabetes3 | Diabetes Dataset 2019 | `Diabetic = yes` | Labels harmonised (`High`/`high`, `" no"`, typos `o` and `0`); ordinal encodings for age band, activity, junk food, stress, BP level; 1 row without target; **632 duplicates (65 %) dropped** | 952 → 319 |
| D11 | diabetes4 | Diabetic Retinopathy Debrecen (UCI) | signs of retinopathy | All numeric; 5 duplicates dropped | 1151 → 1146 |
| D12 | kidney1 | Chronic Kidney Disease, full UCI version | `ckd` | `id` dropped; tabs/spaces in labels (`"ckd\t"`, `"\tno"`); `pcv`, `wc`, `rc` stored as text → numbers; normal/abnormal, present/notpresent, yes/no, good/poor → 1/0; **3 impossible values → NaN** (sodium 4.5; potassium 39 and 47 mEq/L); up to 38 % missing per column | 400 → 400 |
| D13 | kidney2 | Chronic Kidney Disease, 13 features | CKD | **483 mean-imputed placeholders turned back into NaN** (e.g. `Sod = 137.53` ×87): the uploader filled missing values with the column mean on the whole file. 89 % of the rows carrying them are CKD (informative missingness) | 400 → 400 |
| D14 | kidney3 | Kidney stone (urine analysis) | stone | Index column dropped | 90 → 90 |
| D15 | skin1 | HAM10000 metadata | **malignant**: mel, bcc, akiec vs benign nv, bkl, df, vasc | 7 classes in the article. **One row per lesion** (10 015 images of 7 470 lesions; several images of the same lesion would sit in train and test). **`dx_type` dropped (leakage)**: every malignant lesion is histology-confirmed, `follow_up` only exists for benign nevi. Features: age, sex, body site (one-hot; `unknown` → NaN). Metadata only: the information is in the images | 10 015 → 7 470 |
| D16 | skin2 | Dermatology (UCI) | **psoriasis** vs the 5 other erythemato-squamous diseases | 6 classes in the article, all of them diseases, so "sick vs healthy" does not exist. Psoriasis is the most frequent class and the most specifically treated; 8 missing ages imputed | 366 → 366 |

## Leakage audit (automated, n8n workflow 1)

`validate.py` flags, on the prepared data:
- a feature whose single-feature ROC-AUC is ≥ 0.99;
- a feature whose **missingness** alone predicts the target with AUC ≥ 0.90;
- a discrete value covering ≥ 20 % of rows that occurs with only one class (catches one-sided leaks such as `dx_type = follow_up`, which AUC alone misses).

Checked against known leaks: it flags 7 HCC-only columns of the raw liver3 and both `dx_type` dummies of skin1. Flags reviewed by a human and kept as genuine clinical signal are listed in `DatasetSpec.reviewed` (CKD markers: specific gravity, hypertension, diabetes, appetite; psoriasis hallmarks: elongation of the rete ridges, spongiosis), so they do not raise warnings again.
