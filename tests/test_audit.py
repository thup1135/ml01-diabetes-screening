"""Kiểm tra các sửa đổi, không dùng test thật."""
import unittest
import pandas as pd
import numpy as np
from data.download_data import validate, EXPECTED_HASH, fingerprint
from src.data_split import load_data, RAW_PATH
from src.final_eval import main
from src.validation_audit import OUT
from streamlit.testing.v1 import AppTest
from src.data_split import ROOT

class AuditTest(unittest.TestCase):
    @unittest.skipUnless(RAW_PATH.exists(), "Cần CSV gốc")
    def test_exact_fingerprint(self):
        df=load_data()
        self.assertEqual(fingerprint(df),EXPECTED_HASH)
        # Hoán đổi hai hàng khác nhau: kích thước, nhãn, trùng vẫn giữ, hash phải phát hiện.
        ix=np.arange(len(df)); other=next(i for i in range(1,len(df)) if not df.iloc[i].equals(df.iloc[0]))
        ix[0],ix[other]=ix[other],ix[0]
        with self.assertRaises(ValueError):
            validate(df.iloc[ix])
    def test_test_gate(self):
        with self.assertRaises(ValueError):
            main(model_only=False)
    def test_validation_artifacts(self):
        m=pd.read_csv(OUT/"metrics_validation.csv").iloc[0]
        self.assertAlmostEqual(m.AP,.4346173049733166)
        self.assertGreaterEqual(m.Recall,.8)
        fn=pd.read_csv(OUT/"20_ca_am_tinh_gia.csv")
        self.assertEqual(len(fn),20); self.assertTrue(fn.y.eq(1).all() and not fn.pred.any())
        for c in ("Sex","Age"):
            g=pd.read_csv(OUT/f"recall_theo_{c}.csv")
            self.assertEqual(int(g.n.sum()),50736)
            self.assertEqual(int(g.TP.sum()),5657)
        b=pd.read_csv(OUT/"budget_200_exact.csv").iloc[0]
        self.assertLessEqual(b.tested,200);self.assertLess(b.recall,.8)
    def test_shap_demo(self):
        a=AppTest.from_file(str(ROOT/"app/app.py"),default_timeout=120).run()
        a.button[0].click().run(timeout=120)
        self.assertFalse(a.exception)
        self.assertFalse(a.error, str(a.error))
        items=[x.value for x in a.markdown if "điểm phần trăm" in x.value]
        self.assertEqual(len(items),3,items)
