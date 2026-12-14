import io
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from app import MONTH_GRID
from src.dashboard_csv import MAX_BYTES, csv_bytes, read_batch
from src.predict import Predictor, synthetic_records

APP = Path(__file__).resolve().parents[1] / "app.py"


class CsvTests(unittest.TestCase):
    def test_limits_and_malformed_content(self):
        template = synthetic_records()
        header = csv_bytes(template.iloc[:0])
        for data in (b"", b"z" * (MAX_BYTES+1), header, header + b"1,2\n",
                     header.replace(b"PAY_2", b"PAY_0"), header + b"\xff",
                     csv_bytes(template.assign(ID=2)), csv_bytes(template.assign(PAY_0=.3)),
                     csv_bytes(template.assign(PAY_AMT2="invalid")), csv_bytes(template.assign(LIMIT_BAL=float("inf"))),
                     header + (b"0,"*18+b"0\n")*5001):
            with self.subTest(size=len(data)), self.assertRaises(ValueError):
                read_batch(data)

    def test_blank_zero_negative_and_order(self):
        frame = synthetic_records().iloc[::-1, ::-1].copy()
        frame["BILL_AMT1"] = [-5, None]
        raw = read_batch(csv_bytes(frame))
        self.assertEqual(raw.BILL_AMT1.iloc[0], -5)
        self.assertTrue(pd.isna(raw.BILL_AMT1.iloc[1]))
        self.assertEqual(raw.PAY_AMT1.iloc[0], 0)

    def test_month_mapping(self):
        self.assertEqual([r[1] for r in MONTH_GRID], ["PAY_0","PAY_2","PAY_3","PAY_4","PAY_5","PAY_6"])
        self.assertEqual([r[2:] for r in MONTH_GRID], [(f"BILL_AMT{i}", f"PAY_AMT{i}") for i in range(1,7)])
        self.assertEqual((MONTH_GRID[0][0], MONTH_GRID[-1][0]), ("September", "April"))


class DashboardTests(unittest.TestCase):
    def setUp(self):
        # Dashboard workflows must work with training and raw workbook access disabled.
        for target in ("sklearn.pipeline.Pipeline.fit", "pandas.read_excel"):
            p = patch(target, side_effect=AssertionError(target))
            p.start()
            self.addCleanup(p.stop)
        self.app = AppTest.from_file(str(APP), default_timeout=40).run()
        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.error)

    def page(self, name):
        self.app.sidebar.radio[0].set_value(name).run()
        self.assertFalse(self.app.exception)

    def test_profiles(self):
        self.page("Single prediction")
        expected = Predictor.load().predict(synthetic_records())
        for i in (0, 1):
            self.app.button[i].click().run()
            self.app.button[-1].click().run()
            self.assertFalse(self.app.exception)
            result = self.app.session_state["single_result"]
            self.assertAlmostEqual(result["default_score"], expected.default_score.iloc[i])
            self.assertEqual(result["predicted_class"], i)
            self.assertTrue(any(repr(Predictor.load().threshold) in c.value for c in self.app.caption))

    def test_batch_upload_and_download(self):
        self.page("Batch prediction")
        frame = synthetic_records().iloc[::-1]
        self.app.file_uploader[0].upload("example.csv", csv_bytes(frame), "text/csv").run()
        self.assertFalse(self.app.exception)
        result = self.app.dataframe[0].value
        self.assertEqual(result.predicted_class.tolist(), [1, 0])
        self.assertEqual(result.input_row.tolist(), [1, 2])
        self.assertEqual(self.app.download_button[-1].label, "Download predictions")
        restored = pd.read_csv(io.BytesIO(csv_bytes(result)))
        pd.testing.assert_frame_equal(result, restored)
        self.app.file_uploader[0].clear().upload("bad.csv", b"ID\n1\n", "text/csv").run()
        self.assertTrue(self.app.error)
        self.assertEqual(len(self.app.dataframe), 0)

    def test_analytics_and_information(self):
        self.page("Model analytics")
        for name in ("Held-out evaluation", "Development", "Development vs held-out"):
            self.app.main.radio[0].set_value(name).run()
            self.assertFalse(self.app.exception)
            self.assertFalse(self.app.error)
        self.page("Project information")
        self.assertTrue(any("UCI" in m.value for m in self.app.markdown))
