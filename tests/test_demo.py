"""Kiểm tra ứng dụng bằng dữ liệu giả lập trong thư mục tạm."""
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest
from threadpoolctl import threadpool_limits

from src import final_eval as fe
from src.data_split import get_splits, save_split_indices, check_saved_indices


class DemoTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        for folder in ("app", "reports/final", "models"):
            (root / folder).mkdir(parents=True)
        for name in ("app/app.py", "reports/final/bang_nguong.csv"):
            shutil.copyfile(fe.ROOT / name, root / name)
        self.root = root
        self.app = AppTest.from_file(str(root / "app/app.py"), default_timeout=30)

    def test_rule_and_staff(self):
        app = self.app.run()
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value, "23.4")
        app.sidebar.radio[0].set_value("Cán bộ y tế").run()
        self.assertEqual([x.value for x in app.metric], ["355", "110", "29"])
        app.slider[0].set_value(0.13).run()
        self.assertEqual([x.value for x in app.metric], ["374", "113", "27"])

        self.assertTrue(any("**0.26**" in m.value for m in app.markdown))
        app.number_input[0].set_value(0).run()
        self.assertIn("Không có ngưỡng", app.info[0].value)

    def test_packaged_model(self):
        app = AppTest.from_file(str(fe.ROOT / "app/app.py"), default_timeout=30).run()
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].label, "Xác suất ước tính")
        self.assertEqual(app.metric[0].value, "1.4%")
        app.number_input[0].set_value(70)
        app.number_input[2].set_value(100.0)
        app.checkbox[0].check()
        app.checkbox[1].check()
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertGreater(float(app.metric[0].value.rstrip("%")), 13.61)

    def test_training_and_inference(self):
        rng = np.random.default_rng(42)
        cols = pd.read_csv(fe.ROOT / "data/data_dictionary.csv").ten_cot
        df = pd.DataFrame(rng.integers(2, size=(3000, len(cols))), columns=cols)
        df["BMI"] = rng.integers(18, 45, len(df))
        df["Diabetes_binary"] = (df.BMI + rng.normal(0, 5, len(df)) > 37).astype(int)
        idx = self.root / "split.npz"
        save_split_indices(get_splits(df), idx)
        model = self.root / "models/final_model.joblib"
        out = self.root / "reports/final"
        with threadpool_limits(limits=1), patch.object(fe, "load_data", return_value=df), \
                patch.object(fe, "check_saved_indices", lambda d: check_saved_indices(d, idx)), \
                patch.object(fe, "MODEL", model), patch.object(fe, "OUT", out):
            fe.main(model_only=True)
            self.assertFalse((out / "so_sanh_test.csv").exists())
            app = self.app.run()
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.metric[0].label, "Xác suất ước tính")
            self.assertTrue(app.metric[0].value.endswith("%"))
