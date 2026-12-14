"""Run from the project root with python -m src.model_training."""
import hashlib
import json
import platform
import warnings
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from .data_split import financial_groups, group_cv, split_dataset
from .evaluation import probability_metrics, select_threshold, threshold_metrics
from .features import CONFIGURATIONS, ORIGINAL
from .load_data import BASE_DIR, TARGET_COLUMN, load_dataset
from .logistic_numpy import NumpyLogisticRegression
from .preprocessing import make_preprocessor

ROOT = BASE_DIR / "reports" / "model_development"
SEED = 42
# Limited prespecified contrasts. The first recipe is each family's baseline.
RECIPES = {
    "majority": [dict(strategy="most_frequent")],
    "numpy": [dict(learning_rate=.5, l2=.00005, max_iter=300, tol=1e-7)],
    "logistic": [dict(C=c, class_weight=w, solver="lbfgs", max_iter=750, random_state=SEED)
                 for c, w in [(1, None), (.1, None), (10, None), (1, "balanced")]],
    "tree": [dict(max_depth=d, min_samples_leaf=n, class_weight=w, random_state=SEED)
             for d, n, w in [(5, 40, None), (8, 60, None), (5, 40, "balanced")]],
    "forest": [dict(n_estimators=100, max_depth=d, min_samples_leaf=n, class_weight=w,
                    max_features="sqrt", max_samples=.5, n_jobs=1, random_state=SEED)
               for d, n, w in [(10, 10, None), (16, 5, None), (10, 10, "balanced")]],
}
MODELS = dict(majority=DummyClassifier, numpy=NumpyLogisticRegression, logistic=LogisticRegression,
              tree=DecisionTreeClassifier, forest=RandomForestClassifier)


def development_data():
    train = split_dataset(load_dataset())[0]
    fingerprint = hashlib.sha256(train.ID.to_numpy(dtype="<i8").tobytes()).hexdigest()
    if fingerprint != "671c2c4b2dbec2af20a2c1581507b812fba27f134d303d889564ec3268292f82":
        raise ValueError("Training partition changed")
    X = train.loc[:, list(ORIGINAL)]
    return X, train[TARGET_COLUMN], financial_groups(X)


def checked_folds(X, y, groups, cv):
    if not (X.index.equals(y.index) and X.index.equals(groups.index)):
        raise ValueError("Inputs and groups must have identical row order")
    folds = list(cv.split(X, y, groups))
    seen = np.zeros(len(X), dtype=int)
    for fit, val in folds:
        if (groups.iloc[fit].isin(groups.iloc[val]).any() or
                min(y.iloc[fit].nunique(), y.iloc[val].nunique()) != 2):
            raise ValueError("Invalid group or class separation")
        seen[val] += 1
    if not np.all(seen == 1):
        raise ValueError("Each observation must receive one out-of-fold score")
    return folds


def prep_type(family):
    return "linear" if family in ("numpy", "logistic") else "tree"


def fit_fold(X, y, fit, val, family, config, recipe):
    model = MODELS[family](**RECIPES[family][recipe])
    pipe = Pipeline([("prep", make_preprocessor(config, prep_type(family))), ("model", model)])
    start = perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        pipe.fit(X.iloc[fit], y.iloc[fit])
    fit_seconds = perf_counter() - start
    scores = pipe.predict_proba(X.iloc[val])[:, 1]
    info = dict(fit_seconds=fit_seconds, seconds=perf_counter()-start,
                warnings=" | ".join(str(w.message) for w in caught))
    return scores, pipe, info


def evaluate_candidate(X, y, folds, family, config, recipe, stage):
    key = f"{family}-{config}-{recipe}"
    scores = np.full(len(X), np.nan)
    metrics, losses, importance = [], [], []
    for fold, (fit, val) in enumerate(folds, 1):
        p, pipe, info = fit_fold(X, y, fit, val, family, config, recipe)
        scores[val] = p
        model = pipe["model"]
        row = dict(candidate=key, family=family, config=config, recipe=recipe, stage=stage,
                   fold=fold, n_fit=len(fit), n_val=len(val), **info,
                   **probability_metrics(y.iloc[val], p), **threshold_metrics(y.iloc[val], p))
        if family == "numpy":
            row.update(iterations=model.n_iter_, converged=model.converged_,
                       initial_loss=model.loss_history_[0], final_loss=model.loss_history_[-1])
            losses.extend(dict(fold=fold, step=i, loss=v) for i, v in enumerate(model.loss_history_))
        if family in ("logistic", "tree", "forest"):
            values = model.coef_[0] if family == "logistic" else model.feature_importances_
            importance.append(pd.Series(values, index=pipe["prep"].get_feature_names_out()))
        metrics.append(row)
        print(f"{stage} {key} fold {fold}: AP {row['average_precision']:.4f}, "
              f"{row['seconds']:.2f}s", flush=True)
    return metrics, scores, losses, importance


def nested_audit(X, y, groups):
    """Independent prespecified budget: compact trees vs forests, plus a deeper forest."""
    choices = [("tree", "C", 0), ("forest", "C", 0), ("forest", "C", 1)]
    outer = StratifiedGroupKFold(3, shuffle=True, random_state=SEED)
    rows, inner_rows = [], []
    for k, (fit, val) in enumerate(checked_folds(X, y, groups, outer), 1):
        Xi, yi = X.iloc[fit], y.iloc[fit]
        inner = StratifiedGroupKFold(2, shuffle=True, random_state=SEED)
        folds = checked_folds(Xi, yi, groups.iloc[fit], inner)
        best_ap = -1
        for choice in choices:
            metrics, p, _, _ = evaluate_candidate(Xi, yi, folds, *choice, stage=f"inner_{k}")
            inner_rows.extend(metrics)
            ap = np.mean([r["average_precision"] for r in metrics])
            if ap > best_ap:
                best_ap, winner, cutoff = ap, choice, select_threshold(yi, p)
        p, _, info = fit_fold(X, y, fit, val, *winner)
        print(f"outer {k} {winner}: {info['seconds']:.2f}s", flush=True)
        rows.append(dict(fold=k, family=winner[0], config=winner[1], recipe=winner[2],
                         n_fit=len(fit), n_val=len(val), inner_ap=best_ap, **info,
                         **probability_metrics(y.iloc[val], p), **threshold_metrics(y.iloc[val], p, cutoff)))
    return pd.DataFrame(rows), pd.DataFrame(inner_rows)


@threadpool_limits.wrap(limits=1)
def main():
    start = perf_counter()
    folder = ROOT / "tables"
    folder.mkdir(parents=True, exist_ok=True)
    X, y, groups = development_data()
    folds = checked_folds(X, y, groups, group_cv())
    records, summaries, histories = [], [], []
    predictions, effects = {}, {}

    def run(family, config, recipe, stage):
        metrics, p, losses, imp = evaluate_candidate(X, y, folds, family, config, recipe, stage)
        records.extend(metrics)
        key = metrics[0]["candidate"]
        predictions[key] = p
        effects[key] = imp
        histories.extend(losses)
        frame = pd.DataFrame(metrics)
        means = frame[list(probability_metrics(y, p)) +
                      ["accuracy", "balanced_accuracy", "precision", "recall", "specificity", "f1"]].mean()
        summaries.append(dict(candidate=key, family=family, config=config, recipe=recipe, stage=stage,
                              parameters=json.dumps(RECIPES[family][recipe], sort_keys=True),
                              fit_seconds=frame.fit_seconds.sum(), seconds=frame.seconds.sum(), **means))
        pd.DataFrame(records).to_csv(folder / "fold_metrics.csv", index=False)
        pd.DataFrame(summaries).to_csv(folder / "experiments.csv", index=False)

    for family in RECIPES:
        for config in (["A"] if family == "numpy" else CONFIGURATIONS):
            run(family, config, 0, "screen")
    for family in ["logistic", "tree", "forest"]:
        baseline = max((r for r in summaries if r["family"] == family), key=lambda r: r["average_precision"])
        for recipe in range(1, len(RECIPES[family])):
            run(family, baseline["config"], recipe, "tune")

    comparison = pd.DataFrame(summaries).sort_values("average_precision", ascending=False, kind="stable")
    best = comparison.iloc[0]
    cutoff = select_threshold(y, predictions[best.candidate])
    nested, inner = nested_audit(X, y, groups)
    nested.to_csv(folder / "nested_outer.csv", index=False)
    inner.to_csv(folder / "nested_inner.csv", index=False)
    candidate = dict(model_family=best.family, feature_configuration=best.config,
                     preprocessing=prep_type(best.family), hyperparameters=json.loads(best.parameters),
                     proposed_threshold=cutoff, selection_metric="mean fold average precision",
                     random_seed=SEED, validation="5 shuffled stratified financial-group folds on 24,000 training rows; pooled OOF max-F1 cutoff; highest cutoff breaks ties",
                     versions=dict(python=platform.python_version(), sklearn=sklearn.__version__,
                                   numpy=np.__version__, pandas=pd.__version__))
    (ROOT / "candidate.json").write_text(json.dumps(candidate, indent=2) + "\n")
    from .development_report import publish
    publish(ROOT, y, comparison, predictions, pd.DataFrame(histories), effects[best.candidate],
            nested, cutoff, perf_counter()-start)


if __name__ == "__main__":
    main()
