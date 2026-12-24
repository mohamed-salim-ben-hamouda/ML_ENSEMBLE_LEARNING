# Model report (generated)

*Generated 2026-12-24T15:46:18 by `tdsp_ensemble analyze` (n8n workflow 3). Full report with figures: `outputs/reports/report.html`. Discussion: `docs/project/exit_report.md`.*

## RQ1 - Mean ranks (1 = best)

| model                    |   cv_accuracy |   cv_precision |   cv_recall |   cv_f1 |   cv_roc_auc |   cv_auprc |   mean_rank_cv |   mean_rank_test |
|:-------------------------|--------------:|---------------:|------------:|--------:|-------------:|-----------:|---------------:|-----------------:|
| RandomForest             |         2.780 |          2.660 |       3.380 |   2.970 |        2.970 |      3.160 |          2.980 |            4.120 |
| Stacking                 |         3.780 |          4.250 |       3.720 |   3.810 |        3.660 |      3.280 |          3.750 |            3.970 |
| LogisticRegression (ref) |         3.940 |          3.690 |       4.880 |   4.060 |        3.410 |      3.340 |          3.890 |            4.210 |
| XGBoost                  |         4.190 |          3.940 |       4.090 |   3.840 |        3.840 |      3.720 |          3.940 |            3.830 |
| GradientBoosting         |         3.970 |          4.530 |       4.030 |   4.280 |        4.090 |      4.310 |          4.200 |            4.370 |
| AdaBoost                 |         3.590 |          4.440 |       4.250 |   4.310 |        4.440 |      4.470 |          4.250 |            4.230 |
| Bagging                  |         6.000 |          5.500 |       5.000 |   5.440 |        5.720 |      5.910 |          5.590 |            4.810 |
| DecisionTree (ref)       |         7.750 |          7.000 |       6.660 |   7.280 |        7.880 |      7.810 |          7.400 |            6.440 |

## RQ1 - Models vs logistic regression

| model              |   mean diff vs LR (CV F1) |   wins |   ties |   losses |   wilcoxon p |
|:-------------------|--------------------------:|-------:|-------:|---------:|-------------:|
| Bagging            |                    -0.003 |  5.000 |  1.000 |   10.000 |        0.433 |
| RandomForest       |                     0.013 | 10.000 |  2.000 |    4.000 |        0.171 |
| GradientBoosting   |                     0.009 |  8.000 |  0.000 |    8.000 |        0.900 |
| AdaBoost           |                     0.004 |  6.000 |  0.000 |   10.000 |        0.782 |
| XGBoost            |                     0.012 |  6.000 |  1.000 |    9.000 |        1.000 |
| Stacking           |                     0.002 | 10.000 |  1.000 |    5.000 |        0.660 |
| DecisionTree (ref) |                    -0.028 |  2.000 |  0.000 |   14.000 |        0.015 |

## RQ1 - Families

| family    |   mean rank (CV F1) |
|:----------|--------------------:|
| Boosting  |               2.160 |
| Bagging   |               2.410 |
| Reference |               2.690 |
| Stacking  |               2.750 |

## RQ1 - Mean CV F1 per disease

| model                    |   diabetes |   heart |   kidney |   liver |   skin |
|:-------------------------|-----------:|--------:|---------:|--------:|-------:|
| DecisionTree (ref)       |      0.685 |   0.730 |    0.903 |   0.731 |  0.594 |
| LogisticRegression (ref) |      0.753 |   0.756 |    0.882 |   0.745 |  0.645 |
| Bagging                  |      0.726 |   0.752 |    0.912 |   0.761 |  0.617 |
| RandomForest             |      0.748 |   0.767 |    0.921 |   0.777 |  0.631 |
| GradientBoosting         |      0.747 |   0.753 |    0.931 |   0.775 |  0.616 |
| AdaBoost                 |      0.735 |   0.752 |    0.931 |   0.785 |  0.586 |
| XGBoost                  |      0.746 |   0.758 |    0.942 |   0.765 |  0.627 |
| Stacking                 |      0.735 |   0.756 |    0.912 |   0.780 |  0.603 |

## RQ2 - Recall / precision

| model                    |   mean test recall |   mean test precision |   mean CV recall |   mean CV precision |   mean |recall - precision| (CV) |   mean CV AUPRC |   missed cases (FN, test, total) |   false alarms (FP, test, total) |
|:-------------------------|-------------------:|----------------------:|-----------------:|--------------------:|---------------------------------:|----------------:|---------------------------------:|---------------------------------:|
| DecisionTree (ref)       |              0.719 |                 0.747 |            0.726 |               0.764 |                            0.080 |           0.756 |                          342.000 |                          202.000 |
| LogisticRegression (ref) |              0.734 |                 0.795 |            0.742 |               0.808 |                            0.096 |           0.840 |                          343.000 |                          146.000 |
| Bagging                  |              0.742 |                 0.779 |            0.750 |               0.786 |                            0.060 |           0.828 |                          337.000 |                          166.000 |
| RandomForest             |              0.741 |                 0.775 |            0.760 |               0.812 |                            0.089 |           0.847 |                          331.000 |                          173.000 |
| GradientBoosting         |              0.735 |                 0.781 |            0.766 |               0.797 |                            0.077 |           0.836 |                          333.000 |                          163.000 |
| AdaBoost                 |              0.736 |                 0.786 |            0.761 |               0.798 |                            0.079 |           0.834 |                          362.000 |                          140.000 |
| XGBoost                  |              0.744 |                 0.788 |            0.763 |               0.805 |                            0.070 |           0.845 |                          341.000 |                          161.000 |
| Stacking                 |              0.742 |                 0.779 |            0.757 |               0.801 |                            0.107 |           0.842 |                          342.000 |                          157.000 |

## RQ2 - Threshold tuned for 90 % recall

| dataset_id   | model (best CV F1)       |   threshold |   recall @0.5 |   recall @tuned |   precision @0.5 |   precision @tuned |   FN @0.5 |   FN @tuned |   FP @0.5 |   FP @tuned |
|:-------------|:-------------------------|------------:|--------------:|----------------:|-----------------:|-------------------:|----------:|------------:|----------:|------------:|
| diabetes_D10 | GradientBoosting         |       0.165 |         0.444 |           0.778 |            0.667 |              0.609 |        10 |           4 |         4 |           9 |
| diabetes_D11 | LogisticRegression (ref) |       0.293 |         0.631 |           0.902 |            0.846 |              0.683 |        45 |          12 |        14 |          51 |
| diabetes_D8  | RandomForest             |       0.500 |         0.914 |           0.914 |            1.000 |              1.000 |         3 |           3 |         0 |           0 |
| diabetes_D9  | LogisticRegression (ref) |       0.184 |         0.500 |           0.889 |            0.600 |              0.533 |        27 |           6 |        18 |          42 |
| heart_D1     | XGBoost                  |       0.409 |         0.863 |           0.892 |            0.898 |              0.875 |        14 |          11 |        10 |          13 |
| heart_D2     | LogisticRegression (ref) |       0.230 |         0.857 |           0.893 |            0.857 |              0.658 |         4 |           3 |         4 |          13 |
| heart_D3     | AdaBoost                 |       0.433 |         0.821 |           0.893 |            0.719 |              0.714 |         5 |           3 |         9 |          10 |
| heart_D4     | DecisionTree (ref)       |       0.000 |         0.421 |           1.000 |            0.571 |              0.317 |        11 |           0 |         6 |          41 |
| kidney_D12   | AdaBoost                 |       0.500 |         1.000 |           1.000 |            1.000 |              1.000 |         0 |           0 |         0 |           0 |
| kidney_D13   | RandomForest             |       0.500 |         1.000 |           1.000 |            1.000 |              1.000 |         0 |           0 |         0 |           0 |
| kidney_D14   | XGBoost                  |       0.288 |         0.889 |           0.889 |            0.667 |              0.615 |         1 |           1 |         4 |           5 |
| liver_D5     | AdaBoost                 |       0.435 |         0.552 |           0.862 |            0.762 |              0.463 |        13 |           4 |         5 |          29 |
| liver_D6     | Stacking                 |       0.500 |         1.000 |           1.000 |            0.711 |              0.711 |         0 |           0 |        33 |          33 |
| liver_D7     | AdaBoost                 |       0.500 |         0.903 |           0.903 |            0.767 |              0.767 |         6 |           6 |        17 |          17 |
| skin_D15     | LogisticRegression (ref) |       0.072 |         0.192 |           0.932 |            0.592 |              0.251 |       189 |          16 |        31 |         649 |
| skin_D16     | LogisticRegression (ref) |       0.500 |         1.000 |           1.000 |            1.000 |              1.000 |         0 |           0 |         0 |           0 |

## RQ3 - Dataset characteristics and performance

| dataset_id   |   n_rows |   n_features |   log10_rows |   rows_per_feature |   imbalance_ratio |   minority_pct |   positive_pct |   missing_pct |   rows_removed_pct |   best CV F1 |   best CV ROC-AUC |   spread CV F1 (max-min) |   ensemble gain (CV F1) |   mean CV F1 std |   F1 always-positive |   F1 lift over always-positive | winner (CV F1)           |
|:-------------|---------:|-------------:|-------------:|-------------------:|------------------:|---------------:|---------------:|--------------:|-------------------:|-------------:|------------------:|-------------------------:|------------------------:|-----------------:|---------------------:|-------------------------------:|:-------------------------|
| kidney_D14   |       90 |            6 |        1.954 |             15.000 |             1.000 |         50.000 |         50.000 |         0.000 |              0.000 |        0.850 |             0.921 |                    0.186 |                   0.098 |            0.074 |                0.667 |                          0.183 | XGBoost                  |
| diabetes_D8  |      251 |           16 |        2.400 |             15.688 |             2.218 |         31.076 |         68.924 |         0.000 |             51.731 |        0.953 |             0.981 |                    0.030 |                   0.021 |            0.015 |                0.816 |                          0.137 | RandomForest             |
| heart_D4     |      299 |           11 |        2.476 |             27.182 |             2.115 |         32.107 |         32.107 |         0.000 |              0.000 |        0.565 |             0.804 |                    0.044 |                  -0.003 |            0.050 |                0.486 |                          0.079 | DecisionTree (ref)       |
| heart_D3     |      302 |           20 |        2.480 |             15.100 |             1.188 |         45.695 |         45.695 |         0.170 |             70.537 |        0.832 |             0.918 |                    0.070 |                   0.022 |            0.051 |                0.627 |                          0.204 | AdaBoost                 |
| heart_D2     |      303 |           20 |        2.481 |             15.150 |             1.180 |         45.875 |         45.875 |         0.170 |              0.000 |        0.824 |             0.899 |                    0.078 |                  -0.020 |            0.036 |                0.629 |                          0.195 | LogisticRegression (ref) |
| diabetes_D10 |      319 |           17 |        2.504 |             18.765 |             2.505 |         28.527 |         28.527 |         0.850 |             66.492 |        0.718 |             0.905 |                    0.121 |                   0.029 |            0.076 |                0.444 |                          0.274 | GradientBoosting         |
| liver_D5     |      341 |            6 |        2.533 |             56.833 |             1.401 |         41.642 |         41.642 |         0.000 |              1.159 |        0.692 |             0.798 |                    0.101 |                   0.097 |            0.045 |                0.588 |                          0.104 | AdaBoost                 |
| skin_D16     |      366 |           34 |        2.563 |             10.765 |             2.268 |         30.601 |         30.601 |         0.060 |              0.000 |        1.000 |             1.000 |                    0.046 |                   0.000 |            0.023 |                0.469 |                          0.531 | LogisticRegression (ref) |
| kidney_D12   |      400 |           24 |        2.602 |             16.667 |             1.667 |         37.500 |         62.500 |        10.570 |              0.000 |        0.998 |             1.000 |                    0.020 |                   0.002 |            0.011 |                0.769 |                          0.228 | AdaBoost                 |
| kidney_D13   |      400 |           13 |        2.602 |             30.769 |             1.667 |         37.500 |         62.500 |         9.290 |              0.000 |        0.993 |             1.000 |                    0.012 |                   0.005 |            0.015 |                0.769 |                          0.223 | RandomForest             |
| liver_D7     |      450 |            9 |        2.653 |             50.000 |             2.214 |         31.111 |         68.889 |         1.280 |              0.000 |        0.845 |             0.806 |                    0.035 |                   0.029 |            0.030 |                0.816 |                          0.029 | AdaBoost                 |
| liver_D6     |      570 |           10 |        2.756 |             57.000 |             2.476 |         28.772 |         71.228 |         0.070 |              2.230 |        0.832 |             0.725 |                    0.041 |                   0.009 |            0.017 |                0.832 |                          0.000 | Stacking                 |
| diabetes_D9  |      768 |            8 |        2.885 |             96.000 |             1.866 |         34.896 |         34.896 |        10.610 |              0.000 |        0.656 |             0.843 |                    0.069 |                  -0.004 |            0.025 |                0.517 |                          0.139 | LogisticRegression (ref) |
| heart_D1     |      918 |           16 |        2.963 |             57.375 |             1.239 |         44.662 |         55.338 |         1.180 |             22.857 |        0.881 |             0.930 |                    0.035 |                   0.023 |            0.025 |                0.712 |                          0.169 | XGBoost                  |
| diabetes_D11 |     1146 |           19 |        3.059 |             60.316 |             1.122 |         47.120 |         52.880 |         0.000 |              0.434 |        0.735 |             0.821 |                    0.101 |                  -0.008 |            0.025 |                0.692 |                          0.043 | LogisticRegression (ref) |
| skin_D15     |     7470 |           16 |        3.873 |            466.875 |             5.390 |         15.649 |         15.649 |         2.460 |             25.412 |        0.289 |             0.816 |                    0.098 |                  -0.011 |            0.039 |                0.271 |                          0.018 | LogisticRegression (ref) |

## RQ3 - Spearman rho

|                  |   best CV F1 |   best CV ROC-AUC |   spread CV F1 (max-min) |   ensemble gain (CV F1) |   mean CV F1 std |   F1 lift over always-positive |
|:-----------------|-------------:|------------------:|-------------------------:|------------------------:|-----------------:|-------------------------------:|
| log10_rows       |       -0.160 |            -0.210 |                   -0.140 |                  -0.380 |           -0.360 |                         -0.380 |
| n_features       |        0.340 |             0.530 |                   -0.140 |                  -0.430 |           -0.220 |                          0.540 |
| rows_per_feature |       -0.530 |            -0.530 |                   -0.010 |                  -0.250 |           -0.130 |                         -0.660 |
| imbalance_ratio  |       -0.120 |            -0.160 |                   -0.220 |                  -0.090 |           -0.150 |                         -0.160 |
| missing_pct      |        0.070 |             0.240 |                   -0.390 |                  -0.220 |           -0.330 |                          0.210 |
| rows_removed_pct |       -0.220 |            -0.110 |                    0.220 |                   0.270 |            0.250 |                         -0.130 |

## RQ4 - ANN vs median imputation per dataset

| dataset_id   |   missing_pct |   delta_cv_f1 |   delta_cv_auc |   best_cv_f1_median |   best_cv_f1_ann |   nrmse_median |   nrmse_ann |   discrete_acc_median |   discrete_acc_ann |
|:-------------|--------------:|--------------:|---------------:|--------------------:|-----------------:|---------------:|------------:|----------------------:|-------------------:|
| diabetes_D9  |        10.610 |         0.004 |         -0.012 |               0.656 |            0.661 |          1.029 |       0.961 |               nan     |            nan     |
| kidney_D12   |        10.570 |         0.004 |          0.005 |               0.998 |            0.998 |          0.905 |       0.742 |                 0.700 |              0.681 |
| kidney_D13   |         9.290 |        -0.004 |         -0.003 |               0.993 |            0.995 |          0.828 |       0.686 |                 0.625 |              0.685 |
| skin_D15     |         2.460 |        -0.000 |         -0.001 |               0.289 |            0.289 |          1.044 |       1.046 |                 0.902 |              0.893 |
| liver_D7     |         1.280 |        -0.011 |         -0.025 |               0.845 |            0.832 |          1.154 |       1.085 |                 0.583 |              0.700 |
| heart_D1     |         1.180 |        -0.002 |         -0.002 |               0.881 |            0.877 |          1.015 |       0.911 |                 0.707 |              0.865 |
| diabetes_D10 |         0.850 |         0.001 |         -0.000 |               0.718 |            0.702 |          1.387 |       1.314 |                 0.624 |              0.584 |
| heart_D2     |         0.170 |         0.004 |          0.008 |               0.824 |            0.828 |          0.925 |       0.907 |                 0.642 |              0.845 |
| heart_D3     |         0.170 |        -0.003 |          0.000 |               0.832 |            0.838 |          0.891 |       0.857 |                 0.688 |              0.801 |
| liver_D6     |         0.070 |        -0.001 |         -0.001 |               0.832 |            0.833 |          0.923 |       0.615 |                 0.643 |              0.643 |
| skin_D16     |         0.060 |         0.000 |         -0.000 |               1.000 |            1.000 |          0.879 |       0.808 |                 0.729 |              0.758 |

## RQ4 - ANN vs median imputation per model

| model                    |   delta_cv_f1_mean |   delta_cv_roc_auc_mean |   delta_test_f1 |
|:-------------------------|-------------------:|------------------------:|----------------:|
| DecisionTree (ref)       |             -0.001 |                  -0.006 |          -0.014 |
| LogisticRegression (ref) |              0.000 |                  -0.002 |          -0.007 |
| Bagging                  |             -0.002 |                  -0.002 |          -0.008 |
| RandomForest             |             -0.001 |                  -0.004 |           0.001 |
| GradientBoosting         |             -0.003 |                  -0.004 |           0.004 |
| AdaBoost                 |             -0.002 |                  -0.003 |          -0.007 |
| XGBoost                  |              0.000 |                  -0.002 |           0.001 |
| Stacking                 |              0.001 |                  -0.001 |          -0.003 |

## Extra - Nested cross-validation

| model                    |   CV F1 |   nested CV F1 |   difference |   mean rank (CV) |   mean rank (nested) |
|:-------------------------|--------:|---------------:|-------------:|-----------------:|---------------------:|
| XGBoost                  |   0.774 |          0.769 |        0.005 |            3.844 |                3.469 |
| LogisticRegression (ref) |   0.763 |          0.765 |       -0.003 |            4.062 |                3.656 |
| Stacking                 |   0.765 |          0.760 |        0.005 |            3.812 |                3.781 |
| RandomForest             |   0.776 |          0.764 |        0.012 |            2.969 |                3.781 |
| AdaBoost                 |   0.767 |          0.764 |        0.003 |            4.312 |                3.812 |
| GradientBoosting         |   0.772 |          0.759 |        0.013 |            4.281 |                4.625 |
| Bagging                  |   0.760 |          0.756 |        0.004 |            5.438 |                5.438 |
| DecisionTree (ref)       |   0.734 |          0.729 |        0.006 |            7.281 |                7.438 |

## Extra - SMOTE, mean change per dataset

| dataset_id   | minority is the disease   |   f1 change |   recall change |   precision change |   roc_auc change |   auprc change |
|:-------------|:--------------------------|------------:|----------------:|-------------------:|-----------------:|---------------:|
| diabetes_D10 | True                      |      -0.022 |           0.027 |             -0.080 |           -0.011 |         -0.019 |
| diabetes_D8  | False                     |      -0.005 |          -0.014 |              0.004 |            0.001 |          0.001 |
| heart_D4     | True                      |       0.022 |           0.085 |             -0.057 |           -0.008 |         -0.017 |
| liver_D6     | False                     |      -0.112 |          -0.282 |              0.069 |           -0.013 |         -0.003 |
| liver_D7     | False                     |      -0.039 |          -0.104 |              0.030 |           -0.024 |         -0.009 |
| skin_D15     | True                      |       0.227 |           0.539 |             -0.114 |           -0.009 |         -0.008 |
| skin_D16     | True                      |      -0.003 |           0.000 |             -0.007 |           -0.001 |         -0.003 |

## Extra - SMOTE, mean change per model

| model                    |   f1 change |   recall change |   precision change |   roc_auc change |   auprc change |
|:-------------------------|------------:|----------------:|-------------------:|-----------------:|---------------:|
| AdaBoost                 |       0.004 |           0.033 |             -0.033 |           -0.007 |         -0.002 |
| Bagging                  |       0.016 |           0.052 |             -0.021 |           -0.008 |         -0.008 |
| DecisionTree (ref)       |       0.003 |           0.017 |             -0.010 |           -0.018 |         -0.024 |
| GradientBoosting         |      -0.002 |           0.026 |             -0.033 |           -0.009 |         -0.006 |
| LogisticRegression (ref) |       0.014 |           0.051 |             -0.019 |           -0.009 |         -0.005 |
| RandomForest             |       0.013 |           0.037 |             -0.015 |           -0.011 |         -0.013 |
| Stacking                 |       0.015 |           0.025 |             -0.019 |           -0.007 |         -0.008 |
| XGBoost                  |       0.015 |           0.048 |             -0.025 |           -0.006 |         -0.001 |

## Extra - Most important variables of the best model (points of risk)

| dataset_id   | model                    | most important 1                               | most important 2                  | most important 3                    |
|:-------------|:-------------------------|:-----------------------------------------------|:----------------------------------|:------------------------------------|
| diabetes_D10 | GradientBoosting         | Age (13.2)                                     | Takes regular medicine (10.9)     | Sound sleep (hours) (3.2)           |
| diabetes_D11 | LogisticRegression (ref) | Microaneurysms (level 1) (48.7)                | Microaneurysms (level 3) (28.9)   | Microaneurysms (level 2) (13.0)     |
| diabetes_D8  | RandomForest             | Polyuria (15.6)                                | Polydipsia (9.8)                  | Sex (6.1)                           |
| diabetes_D9  | LogisticRegression (ref) | Glucose (16.5)                                 | BMI (9.1)                         | Pregnancies (5.6)                   |
| heart_D1     | XGBoost                  | ST slope (16.6)                                | Chest pain type (11.2)            | ST depression (6.3)                 |
| heart_D2     | LogisticRegression (ref) | Narrowed vessels (0-3) (16.6)                  | Chest pain type (10.6)            | Thallium scan (8.0)                 |
| heart_D3     | AdaBoost                 | Narrowed vessels (0-3) (7.3)                   | Chest pain type (4.8)             | Thallium scan (3.9)                 |
| heart_D4     | DecisionTree (ref)       | Ejection fraction (%) (16.7)                   | Creatinine (12.5)                 | Sodium (9.2)                        |
| kidney_D12   | AdaBoost                 | Haemoglobin (5.7)                              | Urine specific gravity (4.6)      | Creatinine (4.1)                    |
| kidney_D13   | RandomForest             | Creatinine (10.9)                              | Haemoglobin (10.2)                | Urine specific gravity (9.5)        |
| kidney_D14   | XGBoost                  | Calcium (30.8)                                 | Urine specific gravity (14.9)     | Urea (9.7)                          |
| liver_D5     | AdaBoost                 | Gamma-GT enzyme (4.6)                          | ALT enzyme (SGPT) (4.1)           | AST enzyme (SGOT) (2.1)             |
| liver_D6     | Stacking                 | Direct bilirubin (2.8)                         | Total bilirubin (2.1)             | Alkaline phosphatase (1.6)          |
| liver_D7     | AdaBoost                 | How it was found (7.8)                         | Tumour size (2.7)                 | Sex (2.0)                           |
| skin_D15     | LogisticRegression (ref) | Age (6.4)                                      | Body site (6.3)                   | Sex (0.3)                           |
| skin_D16     | LogisticRegression (ref) | Thinning of the suprapapillary epidermis (6.8) | Clubbing of the rete ridges (4.6) | Elongation of the rete ridges (4.5) |

## Extra - Accuracy next to the article

| dataset      |   article best accuracy (%) |   our best accuracy (%) |   difference | checked explanation                                         |
|:-------------|----------------------------:|------------------------:|-------------:|:------------------------------------------------------------|
| heart_D1     |                          95 |                  91.300 |       -3.700 |                                                             |
| heart_D2     |                          89 |                  91.800 |        2.800 |                                                             |
| heart_D3     |                          99 |                  82.000 |      -17.000 | 723 duplicate rows: 79 -> 96 when put back                  |
| heart_D4     |                          99 |                  73.300 |      -25.700 | `time` removed: 75 -> 80 when put back, does not explain 99 |
| liver_D5     |                          82 |                  73.900 |       -8.100 |                                                             |
| liver_D6     |                          80 |                  72.800 |       -7.200 |                                                             |
| liver_D7     |                         100 |                  74.400 |      -25.600 | leaking columns removed: 76 -> 100 when put back            |
| diabetes_D8  |                          98 |                  94.100 |       -3.900 | 269 duplicate rows: 96 -> 99 when put back                  |
| diabetes_D9  |                          77 |                  76.600 |       -0.400 |                                                             |
| diabetes_D10 |                          97 |                  82.800 |      -14.200 | 632 duplicate rows: 83 -> 96 when put back                  |
| diabetes_D11 |                          72 |                  69.100 |       -2.900 |                                                             |
| kidney_D12   |                         100 |                 100.000 |        0.000 |                                                             |
| kidney_D13   |                         100 |                 100.000 |        0.000 |                                                             |
| kidney_D14   |                         100 |                  72.200 |      -27.800 |                                                             |
| skin_D15     |                         100 |                  85.600 |      -14.400 | different task: 2 classes here, 7 in the article            |
| skin_D16     |                          96 |                 100.000 |        4.000 | different task: 2 classes here, 6 in the article            |
