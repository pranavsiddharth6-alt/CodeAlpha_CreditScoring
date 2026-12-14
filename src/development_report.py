"""Publish training-only diagnostics from grouped out-of-fold probabilities."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve, roc_curve

from .evaluation import threshold_metrics


def markdown_table(frame):
    def display(v):
        return f"{v:.4f}" if isinstance(v, float) else str(v)
    lines = [" | ".join(frame.columns), " | ".join(["---"] * len(frame.columns))]
    lines.extend(" | ".join(map(display, row)) for row in frame.itertuples(index=False, name=None))
    return "\n".join(lines)


def publish(root, y, comparison, predictions, history, effects, nested, cutoff, elapsed):
    folder = root / "tables"
    figures = root / "figures"
    figures.mkdir(exist_ok=True)
    best = comparison.iloc[0]
    family_best = comparison.drop_duplicates("family")
    p = predictions[best.candidate]
    cuts = pd.DataFrame([threshold_metrics(y, p, t) for t in [.5, cutoff]])
    comparison.to_csv(folder / "model_comparison.csv", index=False)
    comparison[["candidate", "fit_seconds", "seconds"]].to_csv(folder / "runtimes.csv", index=False)
    cuts.to_csv(folder / "threshold_metrics.csv", index=False)
    history.to_csv(folder / "numpy_losses.csv", index=False)
    pd.DataFrame({"training_row_index": y.index, "default": y.values, "oof_probability": p}
                 ).to_csv(folder / "selected_oof.csv", index=False)

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(figures / f"{name}.png", dpi=140, bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    ordered = comparison.iloc[::-1]
    ax.barh(ordered.candidate, ordered.average_precision, color="steelblue")
    ax.axvline(y.mean(), color="darkorange", linestyle="--", label="Default prevalence")
    ax.legend()
    ax.set(xlabel="Mean fold average precision", title="Training-only model comparison")
    save(fig, "comparison")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for key in family_best.candidate:
        fpr, tpr, _ = roc_curve(y, predictions[key])
        prec, rec, _ = precision_recall_curve(y, predictions[key])
        axes[0].plot(fpr, tpr, label=key)
        axes[1].step(rec, prec, where="post", label=key)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="Out-of-fold ROC")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Out-of-fold precision–recall")
    for ax in axes:
        ax.legend(fontsize=8)
    save(fig, "ranking_curves")

    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    for ax, row in zip(axes, cuts.itertuples()):
        matrix = np.array([[row.tn, row.fp], [row.fn, row.tp]])
        ConfusionMatrixDisplay(matrix, display_labels=["No default", "Default"]).plot(
            ax=ax, colorbar=False, values_format="d", cmap="Blues")
        ax.set_title(f"OOF threshold {row.threshold:.4f}")
    save(fig, "confusion")

    fig, ax = plt.subplots()
    prec, rec, thresholds = precision_recall_curve(y, p)
    f1 = 2*prec*rec / np.maximum(prec+rec, 1e-15)
    for values, name in [(prec, "Precision"), (rec, "Recall"), (f1, "F1")]:
        ax.plot(thresholds, values[:-1], label=name)
    ax.axvline(cutoff, linestyle="--", color="black", label="Selected cutoff")
    ax.set(xlabel="Probability threshold", ylabel="Score", title="Training OOF threshold choice")
    ax.legend()
    save(fig, "threshold")

    fig, ax = plt.subplots()
    for fold, sub in history.groupby("fold"):
        ax.plot(sub.step, sub.loss, label=f"Fold {fold}")
    ax.set(xlabel="Batch gradient update", ylabel="Penalized training objective", title="NumPy logistic convergence")
    ax.legend()
    save(fig, "numpy_loss")

    fig, ax = plt.subplots()
    observed, estimated = calibration_curve(y, p, n_bins=10, strategy="quantile")
    ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.plot(estimated, observed, "o-")
    ax.set(xlabel="Mean OOF probability", ylabel="Observed fraction defaulting",
           title="Development calibration · ten equal-frequency bins", xlim=(0, 1), ylim=(0, 1))
    save(fig, "calibration")

    if effects:
        values = pd.concat(effects, axis=1).mean(axis=1)
        ranked = values.loc[values.abs().sort_values(ascending=False).index]
        ranked.rename("mean_across_folds").rename_axis("feature").to_csv(folder / "feature_summary.csv")
        fig, ax = plt.subplots(figsize=(7, 4.8))
        ranked.head(12).iloc[::-1].plot.barh(ax=ax)
        measure = "Coefficient" if best.family == "logistic" else "Impurity importance"
        ax.set(xlabel=f"Mean fold {measure.lower()}", title="Predictive associations · non-causal")
        save(fig, "feature_summary")

    folds = pd.read_csv(folder / "fold_metrics.csv")
    scratch = folds[folds.family == "numpy"]
    warnings_count = folds.warnings.notna().sum()
    logistic_a = comparison.set_index("candidate").loc["logistic-A-0"]
    scratch_a = comparison.set_index("candidate").loc["numpy-A-0"]
    second = comparison.iloc[1]
    metrics = ["candidate", "average_precision", "roc_auc", "brier", "precision", "recall", "f1", "fit_seconds"]
    report = [
        "# Credit scoring model development",
        f"**{best.candidate}** led the tested candidates with mean fold average precision "
        f"**{best.average_precision:.4f}**. The proposed experimental threshold is **{cutoff:.8f}**. "
        "These are training-only selection estimates. Reusing folds to select the configuration and "
        "hyperparameters, then maximizing pooled OOF F1, can make the selected performance optimistic.",
        "## Model comparison",
        markdown_table(family_best[metrics]),
        "Rows show the best tested recipe per family. Threshold-dependent scores use 0.5. "
        "Metrics are unweighted fold means and times sum five fits including preprocessing. "
        "ROC-AUC and average precision measure ranking. Average precision weights precision by "
        "recall increments. Brier score measures squared probability error (lower is better). "
        "Fold metrics also include balanced accuracy, specificity and all four confusion counts.",
        f"The selected candidate led {second.candidate} by "
        f"{best.average_precision-second.average_precision:.5f} mean AP. That difference alone "
        "does not establish a statistically reliable advantage. Fold-level results, runtime and "
        "Brier score provide additional context for the choice.",
        "## Experiment design",
        "The original ordered training-ID fingerprint guards the 24,000-row development boundary. "
        "All folds group by the original 19 financial inputs before feature selection. Each fold fits "
        "its own preprocessing pipeline. The first stage compares A/B/C for the majority classifier, "
        "L2 logistic regression, depth-limited tree and 100-tree forest. The NumPy classifier uses A. "
        "Stage two tests three additional logistic recipes and two additional recipes per tree family "
        "on each family's strongest stage-one configuration. Highest mean fold AP wins, with earlier "
        "experiments retained for exact ties. Recipe numbers and full explicit parameters appear in "
        "[experiments.csv](tables/experiments.csv). Each forest uses one worker and half-sample bootstraps.",
        f"The development and nested experiments took {elapsed:.1f} seconds including splitting, "
        "preprocessing, scoring and intermediate table writes, before rendering. "
        f"The main comparison recorded {warnings_count} fold fits with warnings. See the warnings column.",
        "## Threshold and probability diagnostics",
        markdown_table(cuts),
        "Both rows pool the same 24,000 out-of-fold scores. A score equal to the cutoff predicts default. "
        "The highest maximizing cutoff breaks F1 ties. Actual lending costs are unknown. A cost-informed "
        "decision may favor another precision/recall trade-off. Reliability bins and Brier score are "
        "development diagnostics. Class weighting can shift probabilities and requires calibration checks.",
        "## Nested check of a limited selection procedure",
        markdown_table(nested[["fold", "family", "config", "recipe", "threshold", "average_precision",
                               "roc_auc", "f1", "precision", "recall"]]),
        f"Mean outer AP was {nested.average_precision.mean():.4f} and mean outer F1 was "
        f"{nested.f1.mean():.4f}. Three grouped outer folds evaluated a prespecified compact C shortlist "
        "(baseline tree, baseline forest and deeper forest). Two grouped inner folds selected the recipe "
        "by mean AP and the cutoff by pooled F1 within each outer fit subset. One fresh pipeline fitted "
        "that subset and scored its outer validation rows. This estimates the compact shortlist procedure. "
        "The broader five-fold search has a different candidate space.",
        "## Scratch optimization",
        f"Zero-initialized full-batch gradient descent used step size 0.5, 300 updates maximum and "
        f"unpenalized bias. The objective is mean binary cross-entropy plus 0.00005 × ||w||² / 2. "
        f"{int(scratch.converged.sum())}/5 folds met the absolute improvement tolerance of 1e−7. "
        f"Training objectives went from {scratch.initial_loss.mean():.6f} to "
        f"{scratch.final_loss.min():.6f}–{scratch.final_loss.max():.6f}. For comparison, sklearn L2 "
        "logistic with C=1 and no class weights corresponds to a mean-loss penalty coefficient "
        "near 1/19,200 on each fit fold. The penalties are close and the optimizers and stopping rules differ.",
        f"On identical configuration A folds, NumPy reached mean AP {scratch_a.average_precision:.4f} "
        f"and ROC-AUC {scratch_a.roc_auc:.4f}, using {scratch_a.fit_seconds:.2f}s across five fits. "
        f"The unweighted sklearn baseline reached AP {logistic_a.average_precision:.4f} and "
        f"ROC-AUC {logistic_a.roc_auc:.4f} in {logistic_a.fit_seconds:.2f}s.",
        "## Reproduction",
        "```bash\nexport OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1\n"
        "export MPLCONFIGDIR=/tmp/codealpha-mpl\n.venv/bin/python -m src.model_training\n"
        ".venv/bin/python -m unittest discover -s tests -v\n```",
        "## Limits and next phase",
        "Only listed recipes were compared. Forest impurity importance can favor variables with more "
        "possible splits, and correlated bill features can share importance. Coefficients and importances "
        "describe associations. Interpretability, fit time, probability error and the precision/recall "
        "trade-off complement the AP ranking. Performance on other cohorts remains unknown.",
        "Freeze the candidate specification and cutoff before future evaluation. Refit the complete "
        "pipeline on the training partition once, then evaluate the held-out partition once. Record "
        "ranking, calibration, threshold metrics and uncertainty. Persist the complete fitted pipeline "
        "with its feature contract, software versions and cutoff after that evaluation.",
        "## Artifacts",
        "\n".join(f"- [{p.stem.replace('_', ' ')}]({p.relative_to(root)})"
                  for p in [root / "candidate.json", *sorted(folder.glob("*.csv")), *sorted(figures.glob("*.png"))]
                  if p.name != "selected_oof.csv"),
    ]
    (root / "model_development.md").write_text("\n\n".join(report)+"\n")
