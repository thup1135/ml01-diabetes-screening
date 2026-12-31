"""Đối chiếu cấu hình Mốc 3 và bảng Mốc 4, không dùng nhãn Test."""
import unittest

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterSampler
from threadpoolctl import threadpool_limits

from src.data_split import ROOT, RAW_PATH, load_data, check_saved_indices, get_splits
from src.evaluate import evaluate
from src.preprocess import logreg_search_space, describe_params, make_logreg


class ValidationTest(unittest.TestCase):
    def test_search_reproduces_original_candidate(self):
        params = ParameterSampler(logreg_search_space(), n_iter=20, random_state=42)
        self.assertIn(dict(C=2.46583, penalty="l1", class_weight=None),
                      [describe_params(p) for p in params])
        self.assertEqual(make_logreg().solver, "liblinear")

    @unittest.skipUnless(RAW_PATH.exists(), "Cần CSV gốc để đối chiếu validation")
    def test_model_and_staff_table(self):
        df = load_data(download=False)
        self.assertTrue(check_saved_indices(df))
        s = get_splits(df)
        saved = joblib.load(ROOT / "models/final_model.joblib")
        self.assertEqual(saved["columns"], list(s.X_val))
        with threadpool_limits(limits=2):
            p = saved["model"].predict_proba(s.X_val)[:, 1]
        metrics = evaluate(s.y_val, p)
        row = pd.read_csv(ROOT / "reports/results_m3.csv").set_index("model").loc["HistGradientBoosting"]
        for key, value in metrics.items():
            self.assertAlmostEqual(row[key], value, places=8)
        self.assertAlmostEqual(metrics["Threshold"], saved["threshold"])
        y = s.y_val.to_numpy() == 1
        table = pd.read_csv(ROOT / "reports/final/bang_nguong.csv")
        np.testing.assert_allclose(table.nguong, np.arange(2, 61) / 100)
        for r in table.itertuples():
            invited = p >= r.nguong
            expected = 1000 * np.array([invited.mean(), (invited & y).mean(), (~invited & y).mean()])
            np.testing.assert_allclose([r.xet_nghiem, r.tim_duoc, r.bo_sot], expected,
                                       rtol=0, atol=1e-6)
