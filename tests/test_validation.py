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

    def test_full_cv_report(self):
        import ast
        import json
        from src.train_trees import SPACES

        report = pd.read_csv(ROOT / "reports/cv_5fold_m3.csv")
        validation = pd.read_csv(ROOT / "reports/results_m3.csv").set_index("model")
        spaces = {"LR": (logreg_search_space(), 20)}
        spaces.update({name: (space, count) for name, (_, space, count) in SPACES.items()})
        self.assertEqual(set(report.model), set(spaces))
        for name, (space, count) in spaces.items():
            with self.subTest(model=name):
                rows = report[report.model == name].sort_values("rank")
                scores = rows[[f"fold{i}" for i in range(1, 6)]].to_numpy()
                self.assertEqual(scores.shape, (count, 5))
                self.assertTrue(((scores >= 0) & (scores <= 1)).all())
                np.testing.assert_allclose(scores.mean(axis=1), rows["mean"], atol=1e-12, rtol=0)
                np.testing.assert_allclose(scores.std(axis=1), rows["std"], atol=1e-12, rtol=0)
                self.assertTrue(rows["mean"].is_monotonic_decreasing)
                candidates = list(ParameterSampler(space, n_iter=count, random_state=42))
                actual = [json.loads(p) for p in rows.params]
                if name == "LR":
                    candidates = [describe_params(p) for p in candidates]
                    actual = [dict(p, C=round(p["C"], 5)) for p in actual]
                    winner = json.loads(validation.loc["LogisticRegression (tinh chỉnh)", "params"])
                else:
                    winner = ast.literal_eval(validation.loc[name, "params"])
                self.assertCountEqual(actual, candidates)
                self.assertEqual(actual[0], winner)
