"""Final-bundle and inference checks use only synthetic customer records."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np
import pandas as pd

from src.features import ORIGINAL
from src.final_evaluation import DEVELOPMENT
from src.predict import (ARTIFACT, FROZEN_SHA, MODELS_DIR, Predictor, class_one_scores,
                         classify, feature_contract, sha256, synthetic_records, validate_candidate,
                         validate_records)


class CandidateTests(unittest.TestCase):
    def test_authoritative_threshold(self):
        path = DEVELOPMENT / "candidate.json"
        candidate = json.loads(path.read_text())
        self.assertEqual(sha256(path), FROZEN_SHA)
        validate_candidate(candidate)
        candidate["proposed_threshold"] = round(candidate["proposed_threshold"], 8)
        with self.assertRaises(ValueError):
            validate_candidate(candidate)

    def test_positive_class_and_cutoff_boundary(self):
        pipe = Mock()
        pipe.classes_ = np.array([1, 0])
        pipe.predict_proba.return_value = np.array([[.7, .3], [.4, .6]])
        np.testing.assert_array_equal(class_one_scores(pipe, synthetic_records()), [.7, .4])
        np.testing.assert_array_equal(classify([.4, .5, .6], .5), [0, 1, 1])


class BundleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.predictor = Predictor.load()
        cls.demo = synthetic_records()

    def test_persisted_equivalence(self):
        meta = json.loads((MODELS_DIR / "model_metadata.json").read_text())
        threshold = json.loads((DEVELOPMENT / "candidate.json").read_text())["proposed_threshold"]
        self.assertEqual(self.predictor.threshold, threshold)
        self.assertEqual(meta["artifact_sha256"], sha256(MODELS_DIR / ARTIFACT))
        self.assertEqual(meta["feature_contract"], feature_contract())
        self.assertEqual(tuple(self.predictor.pipeline.feature_names_in_), ORIGINAL)
        self.assertLessEqual(meta["reload_check"]["max_absolute_error"], 1e-12)
        self.assertTrue(meta["reload_check"]["identical_labels"])
        actual = self.predictor.predict(self.demo)
        expected = class_one_scores(self.predictor.pipeline, self.demo)
        np.testing.assert_allclose(actual.default_score, expected, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(actual.predicted_class, expected >= threshold)

    def test_batch_single_order_and_extra_columns(self):
        before = self.demo.copy()
        full = self.predictor.predict(self.demo)
        for i in range(len(full)):
            pd.testing.assert_frame_equal(full.iloc[[i]], self.predictor.predict(self.demo.iloc[[i]]))
        extra = self.demo.iloc[::-1, ::-1].assign(ID=9, SEX=1, AGE=40, MARRIAGE=1, EDUCATION=1,
                                               **{"default payment next month": 1})
        pd.testing.assert_frame_equal(self.predictor.predict(extra), full.iloc[::-1])
        pd.testing.assert_frame_equal(self.predictor.predict(self.demo), full)
        pd.testing.assert_frame_equal(before, self.demo)

    def test_missing_and_unseen(self):
        frame = self.demo.copy().astype(float)
        frame.loc["example_A", ["PAY_0", "BILL_AMT1"]] = np.nan
        frame.loc["example_B", ["LIMIT_BAL", "PAY_0"]] = [0, 42]
        p = self.predictor.predict(frame)
        self.assertTrue(p.default_score.between(0, 1).all())

    def test_invalid_inputs(self):
        for invalid in [self.demo.drop(columns="PAY_0"), self.demo.iloc[:0],
                        self.demo.assign(PAY_0=1.5), self.demo.assign(PAY_AMT1="bad"),
                        self.demo.assign(LIMIT_BAL=True), self.demo.assign(BILL_AMT1=np.inf),
                        pd.concat([self.demo, self.demo[["PAY_0"]]], axis=1)]:
            with self.subTest(columns=list(invalid)), self.assertRaises(ValueError):
                validate_records(invalid)

    def test_corrupt_bundle_rejected(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in ("model_metadata.json", "feature_contract.json"):
                (folder/name).write_bytes((MODELS_DIR/name).read_bytes())
            (folder/ARTIFACT).write_bytes(b"damaged")
            with self.assertRaisesRegex(ValueError, "checksum"):
                Predictor.load(folder)
            (folder/"feature_contract.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "contract"):
                Predictor.load(folder)
