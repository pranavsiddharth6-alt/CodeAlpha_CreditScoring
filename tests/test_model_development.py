import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from src.data_split import financial_groups, split_dataset
from src.evaluation import probability_metrics, select_threshold, threshold_metrics
from src.features import ORIGINAL
from src.load_data import TARGET_COLUMN, load_dataset
from src.logistic_numpy import NumpyLogisticRegression, loss_gradient, sigmoid
from src.model_training import checked_folds, development_data
from src.preprocessing import make_preprocessor


class OptimizationTests(unittest.TestCase):
    def test_sigmoid_and_extreme_loss(self):
        x = np.array([[-10000.], [0.], [10000.]])
        with np.errstate(over="raise"):
            np.testing.assert_allclose(sigmoid(x[:, 0]), [0, .5, 1])
            loss, dw, db = loss_gradient(x, np.array([1, 0, 0]), np.ones(1), 0, .2)
        self.assertTrue(np.isfinite([loss, *dw, db]).all())

    def test_gradient_weights_and_bias(self):
        x = np.array([[1., 2.], [3., -.4], [.1, .5]])
        y = np.array([1, 0, 0])
        params = np.array([.7, -.6, .9])
        def objective(v):
            return loss_gradient(x, y, v[:-1], v[-1], .3)
        _, dw, db = objective(params)
        eps = 1e-6
        estimated = [(objective(params+v)[0] - objective(params-v)[0])/(2*eps)
                     for v in eps*np.eye(3)]
        np.testing.assert_allclose(estimated, np.r_[dw, db], atol=1e-8)

    def test_deterministic_training_and_prediction(self):
        x = np.array([[-2], [-1], [1], [2]])
        y = np.array([0, 0, 1, 1])
        model = NumpyLogisticRegression()
        with self.assertRaises(NotFittedError):
            model.predict(x)
        model.fit(x, y)
        prob = model.predict_proba(x)
        self.assertEqual(prob.shape, (4, 2))
        self.assertTrue(((prob >= 0) & (prob <= 1)).all())
        np.testing.assert_allclose(prob.sum(axis=1), 1)
        np.testing.assert_array_equal(model.predict(x), y)
        self.assertLess(model.loss_history_[-1], model.loss_history_[0])
        np.testing.assert_array_equal(model.fit(x, y).predict_proba(x), prob)
        with self.assertRaises(ValueError):
            model.fit(x, [0]*4)

    def test_pipeline_and_prohibited_features(self):
        frame = pd.DataFrame(0., index=[4, 9, 12, 13], columns=list(ORIGINAL))
        frame["LIMIT_BAL"] = [10, 20, 30, 40]
        y = [0, 0, 1, 1]
        extras = ["ID", TARGET_COLUMN, "AGE", "SEX", "EDUCATION", "MARRIAGE"]
        augmented = frame.assign(**dict.fromkeys(extras, y))
        pipe = Pipeline([("prep", make_preprocessor("A", "linear")),
                         ("clf", NumpyLogisticRegression())]).fit(augmented, y)
        block = pipe["prep"].transform(augmented)
        self.assertTrue(block.index.equals(frame.index))
        self.assertFalse(set(extras).intersection(block))
        np.testing.assert_array_equal(pipe.predict_proba(augmented),
                                      pipe.predict_proba(augmented.assign(**dict.fromkeys(extras, -99))))


class EvaluationTests(unittest.TestCase):
    def test_metrics_for_default_class(self):
        y, p = [0, 0, 0, 1, 1], [.1, .3, .6, .4, .9]
        row = threshold_metrics(y, p)
        np.testing.assert_equal([row[k] for k in ("tn", "fp", "fn", "tp")], [2, 1, 1, 1])
        self.assertEqual(row["precision"], .5)
        self.assertEqual(row["recall"], .5)
        self.assertAlmostEqual(row["specificity"], 2/3)
        self.assertAlmostEqual(row["balanced_accuracy"], (.5+2/3)/2)
        self.assertEqual(threshold_metrics(y, p, 1)["precision"], 0)
        probs = probability_metrics(y, p)
        self.assertAlmostEqual(probs["brier"], np.mean((np.array(y)-p)**2))
        self.assertAlmostEqual(probs["roc_auc"], 5/6)
        self.assertAlmostEqual(probs["average_precision"], (1+2/3)/2)

    def test_cutoff_maximum_ties_and_duplicate_scores(self):
        self.assertEqual(select_threshold([1, 0, 0, 1], [.9, .8, .7, .6]), .9)
        y, p = [0, 1, 1, 0, 1], [.9, .9, .2, .1, .1]
        expected = max(set(p), key=lambda t: (threshold_metrics(y, p, t)["f1"], t))
        self.assertEqual(select_threshold(y, p), expected)
        with self.assertRaises(ValueError):
            select_threshold(y, [np.nan]*5)


class DevelopmentBoundaryTests(unittest.TestCase):
    def test_training_only_and_group_alignment(self):
        raw = load_dataset()
        train = split_dataset(raw)[0]
        # An opaque holdout exercises the only data ingress of the experiment runner.
        with patch("src.model_training.load_dataset", return_value=raw), patch(
                "src.model_training.split_dataset", return_value=(train, object())):
            X, y, groups = development_data()
        self.assertEqual(X.shape, (24000, 19))
        self.assertEqual(tuple(X), ORIGINAL)
        self.assertTrue(train.index.equals(X.index))
        pd.testing.assert_series_equal(financial_groups(X), groups)
        folds = checked_folds(X, y, groups, StratifiedGroupKFold(3, shuffle=True, random_state=42))
        for fit, val in folds:
            self.assertFalse(groups.iloc[fit].isin(groups.iloc[val]).any())
        with self.assertRaises(ValueError):
            checked_folds(X, y, groups.iloc[::-1], StratifiedGroupKFold(3))
