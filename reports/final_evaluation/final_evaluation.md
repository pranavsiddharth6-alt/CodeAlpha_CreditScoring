# Predicting next-month credit card default

This educational evaluation measures how well the frozen financial-history model ranks defaults and classifies clients in a reserved subset of the historical Taiwanese cohort.

## Frozen candidate and final fit

Candidate SHA-256 `048879736d337a55cc40ba9dbf984738d7a760fa59e1554d1348a2a23e903a3d`. The operating threshold is **0.3137497667775002**. The frozen configuration B uses 19 raw financial fields, 30 predictors before encoding and the existing tree preprocessing pipeline. Forest parameters are `{"class_weight": null, "max_depth": 10, "max_features": "sqrt", "max_samples": 0.5, "min_samples_leaf": 10, "n_estimators": 100, "n_jobs": 1, "random_state": 42}`.

One fit on 24,000 training records (18,691 negatives, 5,309 positives) took 2.20 seconds. Fit warnings: []. Ordered training IDs matched the development fingerprint. The splitter verified zero shared IDs and original financial groups. The saved, reloaded pipeline supplied one score per held-out row in one call. Both cutoffs use score ≥ threshold. Every metric uses these same 6,000 scores, except the majority baseline, which predicts class 0 with default score zero.

## Held-out results

rule | accuracy | balanced_accuracy | precision | recall | specificity | f1 | false_positive_rate | false_negative_rate
--- | --- | --- | --- | --- | --- | --- | --- | ---
conventional | 0.8222 | 0.6538 | 0.6929 | 0.3519 | 0.9557 | 0.4668 | 0.0443 | 0.6481
frozen | 0.7988 | 0.7138 | 0.5438 | 0.5614 | 0.8663 | 0.5525 | 0.1337 | 0.4386
majority | 0.7788 | 0.5000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000

rule | tn | fp | fn | tp | actual_positive | predicted_positive
--- | --- | --- | --- | --- | --- | ---
conventional | 4466 | 207 | 860 | 467 | 1327 | 674
frozen | 4048 | 625 | 582 | 745 | 1327 | 1370
majority | 4673 | 0 | 1327 | 0 | 1327 | 0

The four confusion counts are ordered TN, FP, FN, TP. In matrix form the first row is actual no default (TN, FP), and the second is actual default (FN, TP).

rule | roc_auc | average_precision | brier | log_loss
--- | --- | --- | --- | ---
conventional | 0.7835 | 0.5564 | 0.1338 | 0.4269
frozen | 0.7835 | 0.5564 | 0.1338 | 0.4269
majority | 0.5000 | 0.2212 | 0.2212 | 7.9717

Average precision weights precision by recall increments. Brier and log loss are smaller for better probability forecasts. The majority baseline's log loss uses sklearn's finite clipping.

## Development comparison and reliability

metric | development | held_out | development_basis
--- | --- | --- | ---
roc_auc | 0.7840 | 0.7835 | five-fold mean
average_precision | 0.5580 | 0.5564 | five-fold mean
brier | 0.1345 | 0.1338 | five-fold mean
precision | 0.5404 | 0.5438 | pooled OOF at frozen threshold
recall | 0.5532 | 0.5614 | pooled OOF at frozen threshold
f1 | 0.5467 | 0.5525 | pooled OOF at frozen threshold

Development folds were reused for candidate selection. Development F1, recall and precision also use the pooled predictions that selected the cutoff. The held-out set has a separate role as a final evaluation of those frozen choices.

Mean held-out score was 0.2184 against default prevalence 0.2212. In the highest score bin (600 records), mean score was 0.6522 and observed default frequency was 0.7083. The decile table measures agreement within this sample. No calibration model was fitted.

## Persistence and inference

The joblib bundle contains feature engineering, imputation, encoding and the fitted forest. Artifact SHA-256 is `d9f5428246f21b6bba019d62a425089c09b333dd521264560038b35c5c4da2ac`. Reloaded scores on two synthetic rows had maximum absolute difference 0 (absolute tolerance 1e-12, relative tolerance zero) and identical labels. Use only trusted local joblib files. Pickle deserialization can execute code. A checksum detects corruption but does not authenticate a publisher.

Reproduce from the project root with the recorded environment. The first command repeats the fixed research protocol. Routine inference and tests use the following two commands.

```bash
.venv/bin/python -m src.final_evaluation
.venv/bin/python -m src.predict
.venv/bin/python -m unittest discover -s tests -v
```

```python
from src.predict import Predictor, synthetic_records
predictions = Predictor.load().predict(synthetic_records())
```

synthetic_customer | default_score | predicted_class
--- | --- | ---
example_A | 0.1142 | 0
example_B | 0.7290 | 1

## Scope, ethics and future use

This is an educational default-prediction system. Commercial credit scoring and automated lending decisions would require separate validation and governance. Data reflect six months of 2005 Taiwanese credit card history. Current Indian and international populations require external validation. Financial features can encode demographic and socioeconomic information even when the model excludes ID, target, sex, education, marriage and age. Fairness across groups remains unverified. Predictions express associations. Forest impurity importance is descriptive and potentially biased toward features with more candidate splits.

F1 threshold selection used no explicit lending costs. Treat this test set as evaluated. Future changes require fresh evaluation data. Before any broader use, assess calibration, group-level errors and temporal validity on an independently sourced cohort.

## Artifacts

- [frozen_candidate.json](frozen_candidate.json)
- [development_comparison.csv](tables/development_comparison.csv)
- [held_out_metrics.csv](tables/held_out_metrics.csv)
- [reliability.csv](tables/reliability.csv)
- [comparison.png](figures/comparison.png)
- [confusion_matrices.png](figures/confusion_matrices.png)
- [ranking.png](figures/ranking.png)
- [reliability.png](figures/reliability.png)
- [credit_scoring_pipeline.joblib](../../models/credit_scoring_pipeline.joblib)
- [model_metadata.json](../../models/model_metadata.json)
- [feature_contract.json](../../models/feature_contract.json)
