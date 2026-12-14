# Phase 5 · Credit scoring exploratory analysis

## Population and outcome

The existing group-aware, stratified split (seed 42) supplied 24,000 training records with 25 columns and 24,000 unique IDs. The training frame contains 0 missing cells. All statistics and plot inputs come from this partition. The splitter checks ID and financial-group isolation.

Next-month default occurred in 5,309 records (22.12%). Always predicting class 0 would classify 18,691 correctly (77.88% training baseline accuracy) and miss every default.

## Balances, payments and tails

The median credit limit was NT$140,000 (middle half NT$50,000–240,000). September statements ranged from NT$-165,580 to NT$964,511. September payments had median NT$2,100, maximum NT$873,552 and skewness 15.37. 2,188 payments exceeded the September upper IQR fence.

Across April–September, 1,567 clients had a negative statement and 11,642 made at least one zero payment. A credit balance is one possible explanation for a negative statement. The reason for any individual balance or zero payment is unknown. IQR flags describe tails. All observations were retained.

## Financial behaviour and default

Across clients, the medians of six-month average bills and payments were NT$21,004.00 and NT$2,374.58. The median September-minus-April change in statement balance was NT$916. Each monthly change uses newer minus older. The median September bill-to-limit ratio was 0.316. 0 September ratios were undefined. Ratios require a positive limit and preserve negative and above-limit balances. Income is unavailable.

Delayed months count strictly positive status observations. Maximum delay takes the largest positive code or zero if none was recorded. A zero derived count establishes only the absence of a positive code. Each month contributes once, even when a reported delay spans several months.

For LIMIT_BAL, observed defaults were 1,963/6,165 (31.84%) in group (9999.999, 50000.0] and 777/5,626 (13.81%) in group (240000.0, 1000000.0].

For delayed_months, observed defaults were 1,862/15,926 (11.69%) in group 0 and 777/1,094 (71.02%) in group 6.

For limit and bill, the highest observed rate among cells with at least 30 records was 874/2,720 (32.13%) (limit (9999.999, 50000.0], bill (4841.958, 21004.0]).

For delay and ratio, the highest observed rate among cells with at least 30 records was 44/57 (77.19%) (delayed_months 6, sept_ratio (-0.621, 0.022]).

For bill and payment, the highest observed rate among cells with at least 30 records was 629/1,792 (35.10%) (bill (4841.958, 21004.0], payment (-0.001, 1111.25]).

Amount and ratio bands use training quartiles with tied boundaries collapsed. Interval labels show rounded boundaries. Bill and payment in joint groups are per-client six-month averages. Cells with fewer than 30 observations are flagged in the rate tables. This descriptive threshold does not guarantee precision for larger groups.

## Codebook and limitations

The source covers Taiwanese credit card clients over April–September 2005. PAY_6 denotes April and PAY_0 September. Documented codes and frequencies appear in the category table. Undocumented values retain their original identities. [UCI dataset and variable dictionary](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)

Undocumented EDUCATION codes and counts in clients: 0 (11), 5 (220), 6 (44).

Undocumented MARRIAGE codes and counts in clients: 0 (43).

Undocumented repayment status codes and counts in client-months: -2 (19,520), 0 (76,584).

Demographic distributions describe the sample only. The data provide no basis here for recommending demographic attributes in lending decisions. Observed associations cannot establish causality or generalization to other periods or populations.

## Correlation and repeated records

Of the 78 distinct monetary-feature pairs, 15 reached |r| or |ρ| ≥ 0.8. The largest absolute Pearson correlation was between BILL_AMT2 and BILL_AMT1 (r = 0.951, Spearman ρ = 0.911). Pearson measures linear association and Spearman measures rank association. Both matrices use credit limit, bills and payments. IDs, labels and status or demographic codes are excluded.

There were 0 exact repeats beyond the first and 27 when excluding ID but retaining the target. 741 clients shared financial inputs across 110 repeated groups. 66 financial groups contained both outcomes (613 records). Matching balances and histories alone cannot establish duplicate identities.

## Recommendations for Phase 6

- Keep the held-out fold sealed. Fit any imputer, transformation or feature selection inside training folds with the same financial-group isolation. Exclude ID from predictors.
- Preserve signed balances and zero payments. Compare robust scaling or signed transforms inside training folds before considering tail treatment. Keep the raw amounts for traceability.
- Keep uncertain repayment codes explicit. Evaluate positive-delay summaries independently from undocumented-code indicators. Preserve the month order and denominator checks in any feature pipeline.
- Examine whether monthly averages or changes retain information from highly correlated bill amounts. Compare candidate representations within grouped training validation.
- Preserve repeated clients and mixed-label groups. For later evaluation, report default recall, precision and precision–recall performance alongside accuracy and its majority baseline.

## Figures

- [bivariate rates](figures/bivariate_rates.png)
- [correlations](figures/correlations.png)
- [demographics](figures/demographics.png)
- [distributions](figures/distributions.png)
- [financial boxplots](figures/financial_boxplots.png)
- [joint default rates](figures/joint_default_rates.png)
- [repayment status](figures/repayment_status.png)
- [target](figures/target.png)

## Tables

- [dataset overview](tables/dataset_overview.csv)
- [measurement statistics](tables/measurement_statistics.csv)
- [target](tables/target.csv)
- [category frequencies](tables/category_frequencies.csv)
- [outlier audit](tables/outlier_audit.csv)
- [behaviour statistics](tables/behaviour_statistics.csv)
- [bivariate rates](tables/bivariate_rates.csv)
- [limit and bill](tables/limit_and_bill.csv)
- [delay and ratio](tables/delay_and_ratio.csv)
- [bill and payment](tables/bill_and_payment.csv)
- [duplicate audit](tables/duplicate_audit.csv)
- [strong correlations](tables/strong_correlations.csv)
- [pearson](tables/pearson.csv)
- [spearman](tables/spearman.csv)

Measurement and behaviour statistics use sample variance and standard deviation (n − 1), quartiles, sample skewness and excess kurtosis. Monthly aggregates describe this training sample. A rate is defaults divided by the cell count.
