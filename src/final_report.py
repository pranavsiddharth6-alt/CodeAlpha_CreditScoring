"""Held-out diagnostics from a single precomputed score vector."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve, roc_curve

from .development_report import markdown_table
from .predict import ARTIFACT, MODELS_DIR


def publish(root, development, y, scores, results, meta, demo):
    figures, tables = root / "figures", root / "tables"
    figures.mkdir(exist_ok=True)
    tables.mkdir(exist_ok=True)
    results.to_csv(tables / "held_out_metrics.csv", index=False)
    rows = results.set_index("rule")
    chosen = rows.loc["frozen"]
    candidate = meta["candidate"]
    models = pd.read_csv(development / "tables/model_comparison.csv")
    dev = models.loc[models.candidate == "forest-B-0"].iloc[0]
    thresholds = pd.read_csv(development / "tables/threshold_metrics.csv", converters={"threshold": float})
    op = thresholds.loc[thresholds.threshold == candidate["proposed_threshold"]].iloc[0]
    comparison = pd.DataFrame([
        dict(metric=k, development=float(source[k]), held_out=chosen[k], development_basis=basis)
        for source, basis, names in [(dev, "five-fold mean", ["roc_auc", "average_precision", "brier"]),
                                     (op, "pooled OOF at frozen threshold", ["precision", "recall", "f1"])]
        for k in names])
    comparison.to_csv(tables / "development_comparison.csv", index=False)
    points = pd.DataFrame({"score": scores, "default": y.to_numpy()})
    bins = pd.qcut(points.score, 10, duplicates="drop")
    calibration = points.groupby(bins, observed=True).agg(n=("score", "size"),
                          mean_score=("score", "mean"), default_rate=("default", "mean")).reset_index(drop=True)
    calibration.to_csv(tables / "reliability.csv", index=False)

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(figures / f"{name}.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    for ax, rule in zip(axes, ["conventional", "frozen"]):
        row = rows.loc[rule]
        cm = np.array([[row.tn, row.fp], [row.fn, row.tp]], dtype=int)
        ConfusionMatrixDisplay(cm, display_labels=["No default", "Default"]).plot(
            ax=ax, colorbar=False, cmap="Blues", values_format="d")
        ax.set_title(f"{rule.title()} · cutoff {row.threshold:.5f}")
    save(fig, "confusion_matrices")

    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 4))
    fpr, tpr, _ = roc_curve(y, scores)
    precision, recall, _ = precision_recall_curve(y, scores)
    a.plot(fpr, tpr, label=f"ROC-AUC {chosen.roc_auc:.3f}")
    a.plot([0, 1], [0, 1], "--", color="grey")
    a.set(xlabel="False-positive rate", ylabel="Default recall", title="Held-out ROC")
    b.step(recall, precision, where="post", label=f"Average precision {chosen.average_precision:.3f}")
    b.axhline(y.mean(), color="grey", linestyle="--", label="Default prevalence")
    b.set(xlabel="Default recall", ylabel="Precision", title="Held-out precision–recall")
    for ax in (a, b):
        ax.legend()
    save(fig, "ranking")

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Exact agreement")
    ax.plot(calibration.mean_score, calibration.default_rate, "o-", label="Score deciles")
    ax.set(xlabel="Mean predicted score", ylabel="Observed default fraction", title="Held-out reliability")
    ax.legend()
    save(fig, "reliability")

    fig, ax = plt.subplots(figsize=(8, 4))
    comparison.set_index("metric")[["development", "held_out"]].plot.bar(ax=ax, rot=20)
    ax.set(xlabel="", ylabel="Metric value", title="Development and held-out performance · lower Brier is better")
    save(fig, "comparison")

    parts = [
        "# Predicting next-month credit card default",
        "This educational evaluation measures how well the frozen financial-history model ranks defaults "
        "and classifies clients in a reserved subset of the historical Taiwanese cohort.",
        "## Frozen candidate and final fit",
        f"Candidate SHA-256 `{meta['candidate_sha256']}`. The operating threshold is "
        f"**{candidate['proposed_threshold']!r}**. The frozen configuration B uses 19 raw financial "
        "fields, 30 predictors before encoding and the existing tree preprocessing pipeline. "
        f"Forest parameters are `{json.dumps(candidate['hyperparameters'], sort_keys=True)}`.",
        f"One fit on 24,000 training records (18,691 negatives, 5,309 positives) took "
        f"{meta['fit_seconds']:.2f} seconds. Fit warnings: {meta['fit_warnings']}. Ordered training "
        "IDs matched the development fingerprint. The splitter verified zero shared IDs and original "
        "financial groups. The saved, reloaded pipeline supplied one score per held-out row in one "
        "call. Both cutoffs use score ≥ threshold. Every metric uses these same 6,000 scores, except "
        "the majority baseline, which predicts class 0 with default score zero.",
        "## Held-out results",
        markdown_table(results[["rule", "accuracy", "balanced_accuracy", "precision", "recall",
                                "specificity", "f1", "false_positive_rate", "false_negative_rate"]]),
        markdown_table(results[["rule", "tn", "fp", "fn", "tp", "actual_positive", "predicted_positive"]]),
        "The four confusion counts are ordered TN, FP, FN, TP. In matrix form the first row is "
        "actual no default (TN, FP), and the second is actual default (FN, TP).",
        markdown_table(results[["rule", "roc_auc", "average_precision", "brier", "log_loss"]]),
        "Average precision weights precision by recall increments. Brier and log loss are smaller "
        "for better probability forecasts. The majority baseline's log loss uses sklearn's finite clipping.",
        "## Development comparison and reliability",
        markdown_table(comparison),
        "Development folds were reused for candidate selection. Development F1, recall and precision "
        "also use the pooled predictions that selected the cutoff. The held-out set has a separate "
        "role as a final evaluation of those frozen choices.",
        f"Mean held-out score was {scores.mean():.4f} against default prevalence {y.mean():.4f}. "
        f"In the highest score bin ({int(calibration.n.iloc[-1])} records), mean score was "
        f"{calibration.mean_score.iloc[-1]:.4f} and observed default frequency was "
        f"{calibration.default_rate.iloc[-1]:.4f}. The decile table measures agreement within this "
        "sample. No calibration model was fitted.",
        "## Persistence and inference",
        f"The joblib bundle contains feature engineering, imputation, encoding and the fitted forest. "
        f"Artifact SHA-256 is `{meta['artifact_sha256']}`. Reloaded scores on two synthetic rows "
        f"had maximum absolute difference {meta['reload_check']['max_absolute_error']:.2g} "
        "(absolute tolerance 1e-12, relative tolerance zero) and identical labels. Use only trusted "
        "local joblib files. Pickle deserialization can execute code. A checksum detects corruption "
        "but does not authenticate a publisher.",
        "Reproduce from the project root with the recorded environment. The first command repeats "
        "the fixed research protocol. Routine inference and tests use the following two commands.",
        "```bash\n.venv/bin/python -m src.final_evaluation\n.venv/bin/python -m src.predict\n"
        ".venv/bin/python -m unittest discover -s tests -v\n```",
        "```python\nfrom src.predict import Predictor, synthetic_records\n"
        "predictions = Predictor.load().predict(synthetic_records())\n```",
        markdown_table(demo.rename_axis("synthetic_customer").reset_index()),
        "## Scope, ethics and future use",
        "This is an educational default-prediction system. Commercial credit scoring and automated lending "
        "decisions would require separate validation and governance. Data reflect six months of "
        "2005 Taiwanese credit card history. Current Indian and international populations require external "
        "validation. Financial features can encode demographic and socioeconomic information even when "
        "the model excludes ID, target, sex, education, marriage and age. Fairness across groups remains "
        "unverified. Predictions express associations. Forest impurity importance is descriptive and "
        "potentially biased toward features with more candidate splits.",
        "F1 threshold selection used no explicit lending costs. Treat this test set as evaluated. "
        "Future changes require fresh evaluation data. Before any broader use, assess calibration, "
        "group-level errors and temporal validity on an independently sourced cohort.",
        "## Artifacts",
    ]
    paths = [root / "frozen_candidate.json", *sorted(tables.glob("*.csv")), *sorted(figures.glob("*.png")),
             MODELS_DIR / ARTIFACT, MODELS_DIR / "model_metadata.json", MODELS_DIR / "feature_contract.json"]
    parts.append("\n".join(f"- [{p.name}]({os.path.relpath(p, root)})" for p in paths))
    (root / "final_evaluation.md").write_text("\n\n".join(parts) + "\n")
