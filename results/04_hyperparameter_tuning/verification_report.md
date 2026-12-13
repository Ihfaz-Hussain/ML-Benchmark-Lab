# Ionosphere verification report

1. **Dataset reproduced.** The original ARFF contained 351 observations. Removing one exact duplicate and one constant predictor (`a02`) gave 350 observations and 33 predictors, with 225 good and 125 bad returns. The converted and cleaned inputs agreed in row order and label encoding with the baseline workflow. Evidence: `04_hyperparameter_tuning.ipynb:58`.
2. **Fixed results reproduced.** Yes. The reproduced mean balanced accuracies were 0.8506 for Logistic Regression and 0.9259 for RBF SVM.
3. **Tuned results reproduced.** Yes. The means were 0.8488 for Logistic Regression and 0.9423 for RBF SVM.
4. **Corrected p-values reproduced.** Yes. Fixed p = 0.00124690286, 95% CI [0.032800, 0.117778]. Tuned p = 3.11674245e-05, 95% CI [0.055770, 0.131252]. Evidence: `04_hyperparameter_tuning.ipynb:253`.
5. **Inner-fold standardisation verified.** All 900 candidate-by-inner-fold scaler checks agreed with training-only moments, and the replayed validation scores agreed with the grid search. The refit scalers matched the full outer training partitions. Evidence: `04_hyperparameter_tuning.ipynb:185`.
6. **Outer validation excluded from selection.** All 25 outer partitions had the specified sizes and class counts. Index checks confirmed outer validation rows were absent from both sides of every inner split. GridSearchCV received only outer training rows before prediction. Evidence: `04_hyperparameter_tuning.ipynb:106`, `04_hyperparameter_tuning.ipynb:172`.
7. **RBF SVM versus Logistic Regression.** Yes. The corrected 95% intervals for SVM minus Logistic Regression are above zero in both configurations. The tuned comparison addresses classifier performance after tuning. Establishing an effect of tuning on SVM requires a separate paired comparison.
8. **Coursework and implementation differences.** All supplied numerical references agree at the stated precision. The baseline notebook has Logistic Regression `max_iter=5000` and `random_state=42`; the coursework run uses `max_iter=1000` with the default seed for the LBFGS estimator. Every outer-fold score agreed. Evidence: `03_ionosphere_baseline.ipynb:76`.

Exact fold scores, candidate selections, corrected tests, reference comparisons, and runtime versions are in `fold_scores.csv`, `selected_hyperparameters.csv`, `corrected_tests.csv`, `reported_vs_reproduced.csv`, and `software_versions.csv`. The model summary is in `summary.csv`. Evidence line numbers refer to the notebook JSON files.

Raw ARFF SHA-256: `9438e7cfd6060497209ad23361032ba711d1f6e22844bb4ec4101f4c74dc1abc`

The experiment retained the coursework's explicit `penalty="l2"` setting. scikit-learn 1.9.1 emits a deprecation warning for this argument and schedules its removal for 1.10.
