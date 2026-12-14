# Credit scoring model development

**forest-B-0** led the tested candidates with mean fold average precision **0.5580**. The proposed experimental threshold is **0.31374977**. These are training-only selection estimates. Reusing folds to select the configuration and hyperparameters, then maximizing pooled OOF F1, can make the selected performance optimistic.

## Model comparison

candidate | average_precision | roc_auc | brier | precision | recall | f1 | fit_seconds
--- | --- | --- | --- | --- | --- | --- | ---
forest-B-0 | 0.5580 | 0.7840 | 0.1345 | 0.6658 | 0.3618 | 0.4688 | 19.2304
logistic-B-1 | 0.5420 | 0.7742 | 0.1357 | 0.6725 | 0.3635 | 0.4719 | 2.9671
numpy-A-0 | 0.5349 | 0.7677 | 0.1371 | 0.6769 | 0.3453 | 0.4573 | 12.9768
tree-B-1 | 0.5263 | 0.7663 | 0.1387 | 0.6543 | 0.3628 | 0.4666 | 3.1646
majority-A-0 | 0.2212 | 0.5000 | 0.2212 | 0.0000 | 0.0000 | 0.0000 | 0.5192

Rows show the best tested recipe per family. Threshold-dependent scores use 0.5. Metrics are unweighted fold means and times sum five fits including preprocessing. ROC-AUC and average precision measure ranking. Average precision weights precision by recall increments. Brier score measures squared probability error (lower is better). Fold metrics also include balanced accuracy, specificity and all four confusion counts.

The selected candidate led forest-C-0 by 0.00021 mean AP. That difference alone does not establish a statistically reliable advantage. Fold-level results, runtime and Brier score provide additional context for the choice.

## Experiment design

The original ordered training-ID fingerprint guards the 24,000-row development boundary. All folds group by the original 19 financial inputs before feature selection. Each fold fits its own preprocessing pipeline. The first stage compares A/B/C for the majority classifier, L2 logistic regression, depth-limited tree and 100-tree forest. The NumPy classifier uses A. Stage two tests three additional logistic recipes and two additional recipes per tree family on each family's strongest stage-one configuration. Highest mean fold AP wins, with earlier experiments retained for exact ties. Recipe numbers and full explicit parameters appear in [experiments.csv](tables/experiments.csv). Each forest uses one worker and half-sample bootstraps.

The development and nested experiments took 220.3 seconds including splitting, preprocessing, scoring and intermediate table writes, before rendering. The main comparison recorded 0 fold fits with warnings. See the warnings column.

## Threshold and probability diagnostics

threshold | tn | fp | fn | tp | accuracy | balanced_accuracy | precision | recall | specificity | f1
--- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---
0.5000 | 17727 | 964 | 3388 | 1921 | 0.8187 | 0.6551 | 0.6659 | 0.3618 | 0.9484 | 0.4689
0.3137 | 16193 | 2498 | 2372 | 2937 | 0.7971 | 0.7098 | 0.5404 | 0.5532 | 0.8664 | 0.5467

Both rows pool the same 24,000 out-of-fold scores. A score equal to the cutoff predicts default. The highest maximizing cutoff breaks F1 ties. Actual lending costs are unknown. A cost-informed decision may favor another precision/recall trade-off. Reliability bins and Brier score are development diagnostics. Class weighting can shift probabilities and requires calibration checks.

## Nested check of a limited selection procedure

fold | family | config | recipe | threshold | average_precision | roc_auc | f1 | precision | recall
--- | --- | --- | --- | --- | --- | --- | --- | --- | ---
1 | forest | C | 0 | 0.3183 | 0.5606 | 0.7858 | 0.5464 | 0.5446 | 0.5483
2 | forest | C | 0 | 0.2859 | 0.5407 | 0.7757 | 0.5316 | 0.5072 | 0.5585
3 | forest | C | 0 | 0.3101 | 0.5642 | 0.7820 | 0.5520 | 0.5563 | 0.5478

Mean outer AP was 0.5551 and mean outer F1 was 0.5433. Three grouped outer folds evaluated a prespecified compact C shortlist (baseline tree, baseline forest and deeper forest). Two grouped inner folds selected the recipe by mean AP and the cutoff by pooled F1 within each outer fit subset. One fresh pipeline fitted that subset and scored its outer validation rows. This estimates the compact shortlist procedure. The broader five-fold search has a different candidate space.

## Scratch optimization

Zero-initialized full-batch gradient descent used step size 0.5, 300 updates maximum and unpenalized bias. The objective is mean binary cross-entropy plus 0.00005 × ||w||² / 2. 0/5 folds met the absolute improvement tolerance of 1e−7. Training objectives went from 0.693147 to 0.435117–0.439018. For comparison, sklearn L2 logistic with C=1 and no class weights corresponds to a mean-loss penalty coefficient near 1/19,200 on each fit fold. The penalties are close and the optimizers and stopping rules differ.

On identical configuration A folds, NumPy reached mean AP 0.5349 and ROC-AUC 0.7677, using 12.98s across five fits. The unweighted sklearn baseline reached AP 0.5371 and ROC-AUC 0.7662 in 2.92s.

## Reproduction

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/codealpha-mpl
.venv/bin/python -m src.model_training
.venv/bin/python -m unittest discover -s tests -v
```

## Limits and next phase

Only listed recipes were compared. Forest impurity importance can favor variables with more possible splits, and correlated bill features can share importance. Coefficients and importances describe associations. Interpretability, fit time, probability error and the precision/recall trade-off complement the AP ranking. Performance on other cohorts remains unknown.

Freeze the candidate specification and cutoff before future evaluation. Refit the complete pipeline on the training partition once, then evaluate the held-out partition once. Record ranking, calibration, threshold metrics and uncertainty. Persist the complete fitted pipeline with its feature contract, software versions and cutoff after that evaluation.

## Artifacts

- [candidate](candidate.json)
- [experiments](tables/experiments.csv)
- [feature summary](tables/feature_summary.csv)
- [fold metrics](tables/fold_metrics.csv)
- [model comparison](tables/model_comparison.csv)
- [nested inner](tables/nested_inner.csv)
- [nested outer](tables/nested_outer.csv)
- [numpy losses](tables/numpy_losses.csv)
- [runtimes](tables/runtimes.csv)
- [threshold metrics](tables/threshold_metrics.csv)
- [calibration](figures/calibration.png)
- [comparison](figures/comparison.png)
- [confusion](figures/confusion.png)
- [feature summary](figures/feature_summary.png)
- [numpy loss](figures/numpy_loss.png)
- [ranking curves](figures/ranking_curves.png)
- [threshold](figures/threshold.png)
