"""Inference for the locally generated, trusted Phase 12 model bundle."""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from pandas.api.types import infer_dtype

from .features import BILLS, CONFIGURATIONS, ORIGINAL, PAYMENTS, STATUS
from .load_data import BASE_DIR

MODELS_DIR = BASE_DIR / "models"
ARTIFACT = "credit_scoring_pipeline.joblib"
FROZEN_SHA = "048879736d337a55cc40ba9dbf984738d7a760fa59e1554d1348a2a23e903a3d"


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_candidate(candidate):
    """Pin every value, including threshold, to the approved development JSON."""
    encoded = (json.dumps(candidate, indent=2) + "\n").encode()
    if hashlib.sha256(encoded).hexdigest() != FROZEN_SHA:
        raise ValueError("Candidate differs from the frozen development specification")


def feature_contract():
    return dict(format_version=1, raw_fields=list(ORIGINAL), engineered_configuration=list(CONFIGURATIONS["B"]),
                amounts={"fields": ["LIMIT_BAL", *BILLS, *PAYMENTS], "unit": "NT dollars"},
                statuses={"fields": STATUS, "unit": "integer repayment code"},
                input="Nonempty DataFrame with unique columns. Extra columns ignored. "
                      "Use real numeric values or missing values. Text, booleans and infinity are invalid.",
                months="Amount suffix 1 is September, 6 is April. PAY_0 is September, PAY_6 is April.",
                missing="All 19 columns required. Missing numeric values and undefined ratios use "
                        "training medians. A nonpositive limit makes the ratio undefined.",
                unknown="Codes -2 through 9 have separate indicators. Missing or unseen integer "
                        "codes produce an all-zero block. Positive codes contribute to delay summaries.")


def validate_records(records):
    if not isinstance(records, pd.DataFrame) or records.empty or not records.columns.is_unique:
        raise ValueError("Supply a nonempty DataFrame with unique column names")
    missing = set(ORIGINAL).difference(records)
    if missing:
        raise ValueError(f"Missing required fields: {sorted(missing)}")
    raw = records.loc[:, list(ORIGINAL)].copy()
    for name in ORIGINAL:
        series = raw[name]
        kind = infer_dtype(series.dropna(), skipna=True)
        if series.notna().any() and kind not in ("integer", "floating", "mixed-integer-float"):
            raise ValueError(f"{name} must contain real numbers or missing values")
        values = series.to_numpy(dtype=float, na_value=np.nan)
        if np.isinf(values).any():
            raise ValueError(f"{name} contains infinity")
        if name in STATUS and np.any(np.mod(values[~np.isnan(values)], 1) != 0):
            raise ValueError(f"{name} requires integer codes")
        raw[name] = values
    return raw


def class_one_scores(pipeline, records):
    indices = np.flatnonzero(pipeline.classes_ == 1)
    if len(indices) != 1:
        raise ValueError("Class 1 is missing or ambiguous")
    return pipeline.predict_proba(records)[:, indices[0]]


def classify(scores, threshold):
    return (np.asarray(scores) >= threshold).astype(int)


class Predictor:
    def __init__(self, pipeline, threshold):
        self.pipeline = pipeline
        self.threshold = threshold

    @classmethod
    def load(cls, directory=MODELS_DIR):
        """Only use locally trusted bundles. A checksum cannot authenticate an untrusted publisher."""
        directory = Path(directory)
        meta = json.loads((directory / "model_metadata.json").read_text())
        contract = json.loads((directory / "feature_contract.json").read_text())
        candidate = meta["candidate"]
        validate_candidate(candidate)
        if (meta["format_version"] != 1 or meta["candidate_sha256"] != FROZEN_SHA
                or contract != feature_contract() or meta["feature_contract"] != contract):
            raise ValueError("Bundle metadata or feature contract mismatch")
        path = directory / ARTIFACT
        if sha256(path) != meta["artifact_sha256"]:
            raise ValueError("Pipeline checksum mismatch")
        pipeline = joblib.load(path)
        if (tuple(pipeline.feature_names_in_) != ORIGINAL or
                list(pipeline.classes_) != [0, 1] or
                pipeline["prep"]["features"].kw_args != {"configuration": candidate["feature_configuration"]} or
                any(pipeline["model"].get_params()[key] != value
                    for key, value in candidate["hyperparameters"].items())):
            raise ValueError("Fitted pipeline disagrees with metadata")
        return cls(pipeline, candidate["proposed_threshold"])

    def predict(self, records):
        raw = validate_records(records)
        scores = class_one_scores(self.pipeline, raw)
        return pd.DataFrame({"default_score": scores, "predicted_class": classify(scores, self.threshold)},
                            index=raw.index)


def synthetic_records():
    frame = pd.DataFrame(0, index=["example_A", "example_B"], columns=list(ORIGINAL))
    frame["LIMIT_BAL"] = [120000, 60000]
    for i, name in enumerate(BILLS):
        frame[name] = [8000 + i*1000, 45000 + i*2000]
    for name in PAYMENTS:
        frame[name] = [3000, 0]
    for name in STATUS:
        frame[name] = [-1, 2]
    return frame


if __name__ == "__main__":
    print(Predictor.load().predict(synthetic_records()).to_string())
