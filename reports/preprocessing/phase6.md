# Phase 6 · Financial feature preparation

Three feature sets share the same 24,000 training clients and the same validation folds. The prediction point is after the September statement and payment history is available. All transformations consume only the 19 original financial predictors. The source frame retains identifiers, labels and demographics for linkage and possible later fairness evaluation.

## Feature contracts

Names below are in returned order before categorical encoding.

- **A · Original (19)** — `LIMIT_BAL`, `PAY_0`, `PAY_2`, `PAY_3`, `PAY_4`, `PAY_5`, `PAY_6`, `BILL_AMT1`, `BILL_AMT2`, `BILL_AMT3`, `BILL_AMT4`, `BILL_AMT5`, `BILL_AMT6`, `PAY_AMT1`, `PAY_AMT2`, `PAY_AMT3`, `PAY_AMT4`, `PAY_AMT5`, `PAY_AMT6`.
- **B · Expanded (30)** — A followed by the 11 rows in the formula table, in order. Some features are deliberately redundant with the monthly inputs. A linear model with this set will need regularization.
- **C · Compact (14)** — `LIMIT_BAL`, `PAY_0`, `BILL_AMT1`, `PAY_AMT1`, `average_bill`, `average_payment`, `max_positive_delay`, `delayed_months`, `zero_payment_months`, `negative_bill_months`, `bill_change_Apr_Sep`, `payment_change_Apr_Sep`, `bill_std`, `payment_std`. September levels anchor the histories. All 15 bill-month pairs had Pearson correlation above 0.8 in training. C summarizes the other months and omits the ratio because its numerator and denominator are both present.

## Engineered features

Each formula uses a single customer's six observations from April through September. Amount suffix 6 is April and suffix 1 is September. Repayment history runs from PAY_6 to PAY_0 over the same period.

| Feature | Formula | Units |
|---|---|---|
| bill_to_limit_Sep | September bill / positive credit limit. Missing or nonpositive limit gives NaN. | Ratio |
| average_bill | Sum of six signed statements / 6 | NT$ |
| average_payment | Sum of six payments / 6, including zeros | NT$ |
| max_positive_delay | Maximum of zero and the six repayment codes | Delay code (9 denotes 9+ months) |
| delayed_months | Count of observed months with code > 0 | Months |
| zero_payment_months | Count of payments equal to zero | Months |
| negative_bill_months | Count of statements below zero | Months |
| bill_change_Apr_Sep | BILL_AMT1 − BILL_AMT6 | NT$ |
| payment_change_Apr_Sep | PAY_AMT1 − PAY_AMT6 | NT$ |
| bill_std | Population standard deviation of six bills, divisor 6 | NT$ |
| payment_std | Population standard deviation of six payments, divisor 6 | NT$ |

Six-month statistics require all six relevant observations. Endpoint changes require both endpoints. Negative bills and zero payments contribute their recorded values. A zero delay count only indicates the absence of a positive code. Income is unavailable for this cohort.

## Preprocessing inside each fold

Use `make_preprocessor(configuration, family)` as the first step of a fresh scikit-learn Pipeline with the future estimator as its last step. Pass raw financial columns to cross-validation. Each clone learns its own numeric medians and, for the linear family, means and population standard deviations from that fold's fit rows. Median imputation limits sensitivity to tails. A numeric column entirely missing during fit is retained with zero as its fallback fill. The raw engineered ratio remains NaN until imputation. This fallback has no financial interpretation.

For linear models, StandardScaler brings NT-dollar amounts, counts and ratios onto comparable scales. Signed amounts are retained without logarithms or clipping. Heavy tails can still affect the scale. For trees, measures keep their original units after imputation.

Both families one-hot encode each retained repayment month separately. The fixed vocabulary is −2, −1, 0, and 1 through 9. Separate indicators preserve the unresolved meanings of −2 and 0. Missing and unseen codes produce an all-zero block. This encoding trades some additional width for avoiding an assumed numerical distance between codes. Numeric columns come first in configuration order, followed by status blocks in configuration order, ascending by code. Use `get_feature_names_out()` after fitting. Encoded widths are 85, 96 and 25 respectively. Pandas output retains original row indices.

## Group-aware validation and evaluation

Obtain the original split using `split_dataset(load_dataset())`. Work only with the first frame. Construct groups once from its 19 original financial columns, before selecting a configuration. Group numbers are local to the frame. Reuse the same aligned group vector for every experiment. This keeps identical financial histories together even when observed labels conflict.

```python
from src.data_split import financial_groups, group_cv, split_dataset
from src.features import ORIGINAL
from src.load_data import TARGET_COLUMN, load_dataset
from src.preprocessing import make_preprocessor

train = split_dataset(load_dataset())[0]
X = train.loc[:, list(ORIGINAL)]
y = train[TARGET_COLUMN]
groups = financial_groups(X)
folds = list(group_cv().split(X, y, groups))
preprocessor = make_preprocessor("C", "linear")  # unfitted
```

Five shuffled stratified group folds use seed 42. Stratification is approximate because a group moves as a unit. The majority baseline gives 77.88% accuracy and 0% default recall. Use the scorer names in `SCORING` for accuracy, default-class precision, recall, F1, ROC-AUC and average precision. Average precision weights precision by successive increases in recall. Compute it and ROC-AUC from continuous scores. For thresholded out-of-fold predictions, use `sklearn.metrics.confusion_matrix(y, predictions, labels=[0, 1])` with true labels on rows and predicted labels on columns.

## Model development after Phase 6

1. **Phase 7.** Compare regularized Logistic Regression across A/B/C on the same grouped folds. Compare unweighted and balanced class weights as estimator settings. Keep all preprocessing inside each candidate pipeline.
2. **Phase 8.** Compare Decision Trees on the same folds. Tune depth and minimum leaf size to control variance.
3. **Phase 9.** Compare Random Forests with the same feature sets, class-weight options and scoring protocol. If selecting hyperparameters and estimating generalization in the same development run, use inner group-aware folds for tuning.
4. **Phase 10.** Select a configuration and decision threshold from training-only out-of-fold results using an explicit precision/recall or error-cost criterion. Freeze those choices, refit on the 24,000 development records, then evaluate once on the reserved partition. Report the confusion matrix and subgroup uncertainty if fairness evaluation is undertaken.

Historical data from one cohort limit external validity. Matching financial histories can have conflicting outcomes, and removing demographics from predictors cannot establish fairness. Phase 6 preserved every record and used no resampling or predictive estimator.

## Verification results

The original splitter and refactored splitter returned the same ordered training IDs (SHA-256 `671c2c4b2dbec2af20a2c1581507b812fba27f134d303d889564ec3268292f82`). The workbook SHA-256 matched the Phase 5 checksum, `30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933`. Training contained 18,691 class-0 and 5,309 class-1 records. The 6,000 held-out rows were isolated by both ID and original financial history.

| Fold | Fit rows | Validation rows | Validation class 0 | Validation class 1 | Shared financial groups |
|---|---:|---:|---:|---:|---:|
| 1 | 19,202 | 4,798 | 3,737 | 1,061 | 0 |
| 2 | 19,196 | 4,804 | 3,740 | 1,064 | 0 |
| 3 | 19,199 | 4,801 | 3,739 | 1,062 | 0 |
| 4 | 19,201 | 4,799 | 3,738 | 1,061 | 0 |
| 5 | 19,202 | 4,798 | 3,737 | 1,061 | 0 |

All training rows appeared exactly once in validation. All six preprocessing combinations were fitted on fold 1's fit rows and applied to its validation rows. Each returned finite numeric values, consistent names and aligned indices. Synthetic cases covered nonpositive limits, unseen codes and a fit subset with entirely undefined ratios.

Run `MPLCONFIGDIR=/tmp/codealpha-mpl .venv/bin/python -m unittest discover -s tests -v` from the project root. **Seven tests passed** in the project environment. An additional run of the existing EDA entry point using a temporary output directory completed and produced 14 CSVs and eight PNGs.
