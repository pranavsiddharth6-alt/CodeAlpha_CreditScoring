"""Phase 6 contract tests. Development fits use the first grouped training fold."""
import hashlib
import unittest

import numpy as np
import pandas as pd
from sklearn.base import clone

from src import eda
from src.data_split import financial_groups, group_cv, split_dataset
from src.features import BILLS, CONFIGURATIONS, ENGINEERED, ORIGINAL, PAYMENTS, STATUS, build_features
from src.load_data import DATA_PATH, TARGET_COLUMN, load_dataset
from src.preprocessing import make_preprocessor


class FeatureTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame(0, index=[8, 2], columns=list(ORIGINAL))
        self.frame["LIMIT_BAL"] = [100, -10]
        self.frame[BILLS] = [[-10, 0, 5, 10, 15, -20]] * 2
        self.frame[PAYMENTS] = [[0, 1, 2, 3, 4, 5]] * 2
        self.frame[STATUS] = [[-2, 0, -1, 2, 0, 3], [-2, 0, -1, 0, 0, -2]]

    def test_formulas_and_chronology(self):
        result = build_features(self.frame, "B")
        expected = [-.2, 0, 2.5, 3, 2, 1, 2, -10, 5,
                    np.std([-10, 0, 5, 10, 15, -20]), np.std(range(6))]
        np.testing.assert_allclose(result.loc[8, list(ENGINEERED)], expected)
        self.assertEqual(result.loc[2, "delayed_months"], 0)
        self.assertEqual(result.loc[2, "max_positive_delay"], 0)
        self.assertTrue(np.isnan(result.loc[2, "bill_to_limit_Sep"]))

    def test_schema_determinism_and_no_leakage(self):
        extras = ["ID", TARGET_COLUMN, "SEX", "MARRIAGE", "AGE", "EDUCATION"]
        frame = self.frame.assign(**dict.fromkeys(extras, 0))
        before = frame.copy()
        for config, names in CONFIGURATIONS.items():
            result = build_features(frame, config)
            self.assertEqual(list(result), list(names))
            self.assertFalse(set(extras).intersection(result))
            changed = frame.assign(**dict.fromkeys(extras, 9)).iloc[:, ::-1]
            pd.testing.assert_frame_equal(result, build_features(changed, config))
            pd.testing.assert_frame_equal(result, build_features(frame, config))
        pd.testing.assert_frame_equal(before, frame)
        self.assertEqual(len(set(ORIGINAL)), 19)

    def test_imputation_and_unseen_codes(self):
        valid = self.frame.copy()
        valid["LIMIT_BAL"] = [0, -10]
        valid["PAY_0"] = 42
        for family in ("linear", "tree"):
            prep = make_preprocessor("B", family)
            fitted = prep.fit(self.frame)
            encoded = fitted.transform(valid)
            self.assertTrue(np.isfinite(encoded).all().all())
            self.assertTrue(encoded.filter(regex="^PAY_0_").eq(0).all().all())
            fill = -.2 if family == "tree" else 0
            np.testing.assert_allclose(encoded.bill_to_limit_Sep, fill)
            # A fit fold with no defined ratios still retains the feature.
            self.assertTrue(np.isfinite(prep.fit_transform(valid)).all().all())


class PartitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.holdout = split_dataset(load_dataset())
        cls.groups = financial_groups(cls.train)
        cls.y = cls.train[TARGET_COLUMN]
        cls.folds = list(group_cv().split(cls.train, cls.y, cls.groups))

    def test_workbook_and_partition(self):
        digest = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
        self.assertEqual(digest, "30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933")
        self.assertEqual(self.train.shape, (24000, 25))
        self.assertEqual(len(self.holdout), 6000)
        self.assertEqual(self.y.value_counts().to_dict(), {0: 18691, 1: 5309})
        digest = hashlib.sha256(self.train.ID.to_numpy(dtype="<i8").tobytes()).hexdigest()
        self.assertEqual(digest, "671c2c4b2dbec2af20a2c1581507b812fba27f134d303d889564ec3268292f82")
        self.assertFalse(self.train.ID.isin(self.holdout.ID).any())
        self.assertTrue(self.train.index.intersection(self.holdout.index).empty)

    def test_folds(self):
        pd.testing.assert_index_equal(self.groups.index, self.train.index)
        seen = []
        for number, (fit, val) in enumerate(self.folds, 1):
            self.assertFalse(self.groups.iloc[fit].isin(self.groups.iloc[val]).any())
            self.assertEqual(set(self.y.iloc[val]), {0, 1})
            self.assertEqual(set(self.y.iloc[fit]), {0, 1})
            seen.extend(val)
            print(f"Fold {number}: fit={len(fit)}, validation={len(val)}, "
                  f"class counts={self.y.iloc[val].value_counts().sort_index().tolist()}")
        np.testing.assert_array_equal(sorted(seen), np.arange(len(self.train)))

    def test_fold_local_pipelines(self):
        fit, val = self.folds[0]
        X = self.train.loc[:, list(ORIGINAL)]
        for configuration in CONFIGURATIONS:
            for family in ("linear", "tree"):
                with self.subTest(configuration=configuration, family=family):
                    prep = clone(make_preprocessor(configuration, family))
                    developed = prep.fit_transform(X.iloc[fit])
                    validated = prep.transform(X.iloc[val])
                    for positions, block in [(fit, developed), (val, validated)]:
                        pd.testing.assert_index_equal(block.index, self.groups.iloc[positions].index)
                        self.assertEqual(block.columns.tolist(), list(prep.get_feature_names_out()))
                        self.assertTrue(np.isfinite(block).all().all())
                    if family == "linear":
                        self.assertAlmostEqual(developed.LIMIT_BAL.mean(), 0)
                        np.testing.assert_allclose(validated.LIMIT_BAL,
                            (X.iloc[val].LIMIT_BAL - X.iloc[fit].LIMIT_BAL.mean()) /
                            X.iloc[fit].LIMIT_BAL.std(ddof=0))
                    else:
                        np.testing.assert_array_equal(validated.LIMIT_BAL, X.iloc[val].LIMIT_BAL)

    def test_eda_compatibility(self):
        legacy = eda.financial_behaviour(self.train)
        expanded = build_features(self.train, "B")
        for name in legacy.columns.intersection(ENGINEERED):
            pd.testing.assert_series_equal(legacy[name], expanded[name])


if __name__ == "__main__":
    unittest.main()
