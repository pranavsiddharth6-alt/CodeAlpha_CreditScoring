"""Reproduce a single frozen fit and held-out evaluation. Run as a module."""
import hashlib
import json
import platform
import warnings
from importlib.metadata import version
from time import perf_counter
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from .data_split import split_dataset
from .evaluation import probability_metrics, threshold_metrics
from .features import ORIGINAL
from .load_data import BASE_DIR, DATA_PATH, TARGET_COLUMN, load_dataset
from .model_training import MODELS
from .predict import (ARTIFACT, FROZEN_SHA, MODELS_DIR, Predictor, class_one_scores,
                      classify, feature_contract, sha256, synthetic_records, validate_candidate)
from .preprocessing import make_preprocessor

REPORT = BASE_DIR / "reports" / "final_evaluation"
DEVELOPMENT = BASE_DIR / "reports" / "model_development"
WORKBOOK_SHA = "30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933"
TRAIN_IDS = "671c2c4b2dbec2af20a2c1581507b812fba27f134d303d889564ec3268292f82"


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def freeze_candidate():
    path = DEVELOPMENT / "candidate.json"
    if sha256(path) != FROZEN_SHA:
        raise ValueError("Candidate file fingerprint mismatch")
    candidate = json.loads(path.read_text())
    validate_candidate(candidate)
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(REPORT / "frozen_candidate.json", dict(sha256=FROZEN_SHA, candidate=candidate))
    return candidate


def partitions():
    if sha256(DATA_PATH) != WORKBOOK_SHA:
        raise ValueError("Workbook fingerprint mismatch")
    train, test = split_dataset(load_dataset())  # Includes ID and financial-group isolation checks.
    for frame, shape, counts in [(train, (24000, 25), {0: 18691, 1: 5309}),
                                 (test, (6000, 25), {0: 4673, 1: 1327})]:
        if frame.shape != shape or frame[TARGET_COLUMN].value_counts().to_dict() != counts:
            raise ValueError("Partition dimensions or labels changed")
    if hashlib.sha256(train.ID.to_numpy(dtype="<i8").tobytes()).hexdigest() != TRAIN_IDS:
        raise ValueError("Training identity mismatch")
    return train, test


def evaluate_scores(y, scores, threshold):
    row = threshold_metrics(y, scores, threshold)
    return dict(**row, **probability_metrics(y, scores), log_loss=log_loss(y, scores, labels=[0, 1]),
                actual_positive=row["tp"]+row["fn"], predicted_positive=row["tp"]+row["fp"],
                false_positive_rate=1-row["specificity"], false_negative_rate=1-row["recall"])


@threadpool_limits.wrap(limits=1)
def main():
    from .final_report import publish
    candidate = freeze_candidate()
    train, test = partitions()
    pipe = Pipeline([("prep", make_preprocessor(candidate["feature_configuration"], candidate["preprocessing"])),
                     ("model", MODELS[candidate["model_family"]](**candidate["hyperparameters"]))])
    start = perf_counter()
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        pipe.fit(train.loc[:, list(ORIGINAL)], train[TARGET_COLUMN])
    seconds = perf_counter()-start
    threshold = candidate["proposed_threshold"]
    contract = feature_contract()
    meta = dict(format_version=1, candidate=candidate, candidate_sha256=FROZEN_SHA, feature_contract=contract,
                class_labels={"0": "no default", "1": "default next month"},
                training_rows=len(train), training_id_sha256=TRAIN_IDS, workbook_sha256=WORKBOOK_SHA,
                training_data_sha256=hashlib.sha256(train.to_numpy(dtype="<i8").tobytes()).hexdigest(),
                fingerprint_encoding="All training cells in workbook column order, split row order, little-endian int64 C order",
                split="Phase 4 stratified financial-group split, seed 42; zero shared IDs and financial groups",
                fit_seconds=seconds, fit_warnings=[str(w.message) for w in captured],
                versions={p: version(p) for p in ["numpy", "pandas", "scikit-learn", "joblib",
                                                    "python-calamine", "matplotlib", "scipy", "threadpoolctl"]},
                python=platform.python_version(), limitations=[
                    "Historical Taiwanese credit card cohort; external generalization unverified.",
                    "Scores have limited calibration evidence. Financial features may proxy demographics.",
                    "Educational use. Commercial scoring and automated lending decisions require separate validation."])
    MODELS_DIR.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=MODELS_DIR) as temp:
        from pathlib import Path
        stage = Path(temp)
        joblib.dump(pipe, stage / ARTIFACT, compress=3)
        meta["artifact_sha256"] = sha256(stage / ARTIFACT)
        write_json(stage / "feature_contract.json", contract)
        write_json(stage / "model_metadata.json", meta)
        restored = Predictor.load(stage)
        demo = synthetic_records()
        original = class_one_scores(pipe, demo)
        replay = restored.predict(demo)
        np.testing.assert_allclose(original, replay.default_score, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(classify(original, threshold), replay.predicted_class)
        meta["reload_check"] = dict(fixture="two synthetic rows", absolute_tolerance=1e-12,
                                    max_absolute_error=float(abs(original-replay.default_score).max()),
                                    identical_labels=True)
        # Exactly one held-out score call. All downstream consumers share this vector.
        scores = class_one_scores(restored.pipeline, test.loc[:, list(ORIGINAL)])
        y = test[TARGET_COLUMN]
        majority = int(train[TARGET_COLUMN].mode().iloc[0])
        rows = pd.DataFrame([dict(rule=name, **evaluate_scores(y, p, t)) for name, p, t in
                             [("conventional", scores, .5), ("frozen", scores, threshold),
                              ("majority", np.full(len(y), float(majority)), .5)]])
        meta["held_out_results"] = rows.to_dict("records")
        write_json(stage / "model_metadata.json", meta)
        for name in (ARTIFACT, "feature_contract.json", "model_metadata.json"):
            (stage / name).replace(MODELS_DIR / name)
    publish(REPORT, DEVELOPMENT, y, scores, rows, meta, replay)
    print(rows.to_string(index=False))
    print("Fit seconds:", seconds)


if __name__ == "__main__":
    main()
