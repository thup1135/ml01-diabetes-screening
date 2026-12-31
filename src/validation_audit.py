"""Mốc 4 bổ sung: dùng mô hình đã chốt và CHỈ validation, không mở test."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             confusion_matrix, precision_score, recall_score, roc_auc_score)
from threadpoolctl import threadpool_limits
from .data_split import ROOT, SEED, get_splits, load_data, check_saved_indices
from .evaluate import evaluate

OUT = ROOT / "reports" / "validation"
MODEL = ROOT / "models" / "final_model.joblib"

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_data()
    if not check_saved_indices(df):
        raise ValueError("Chỉ số chia không khớp dữ liệu.")
    s = get_splits(df)
    b = joblib.load(MODEL)  # Chỉ nạp file mô hình tin cậy của nhóm.
    X, y = s.X_val, s.y_val
    if list(X.columns) != b["columns"]:
        raise ValueError("Thứ tự đặc trưng không khớp mô hình.")
    with threadpool_limits(limits=2):
        p = b["model"].predict_proba(X)[:, 1]
    t = float(b["threshold"])
    # Ngưỡng không đổi; xác nhận đúng kết quả validation cũ trước khi phân tích.
    m = evaluate(y, p)
    expected = pd.read_csv(ROOT / "reports/results_m3.csv").set_index("model").loc["HistGradientBoosting"]
    for k, v in m.items():
        if not np.isclose(v, expected[k], atol=1e-8, rtol=0):
            raise ValueError(f"Kết quả validation không khớp mô hình đã công bố: {k}")
    assert np.isclose(t, m["Threshold"], atol=1e-12, rtol=0)
    d = X.assign(y=y, p=p, pred=p >= t)
    # Recall theo từng nhóm; mẫu số là số người nhãn 1, không phải cả nhóm.
    for c in ["Sex", "Age"]:
        g = d.groupby(c).agg(n=("y", "size"), so_ca_duong=("y", "sum"))
        tp = d[d.y.eq(1) & d.pred].groupby(c).size()
        g["TP"] = tp.reindex(g.index, fill_value=0)
        g["Recall"] = g.TP / g.so_ca_duong.replace(0, np.nan)
        g.reset_index().to_csv(OUT / f"recall_theo_{c}.csv", index=False)
    pos = d[d.y.eq(1)]
    fn = pos[~pos.pred]
    tp = pos[pos.pred]
    assert len(fn) >= 20
    # Chỉ mẫu khảo sát mã hóa, không lưu index/ID; không dùng các mẫu này để đổi ngưỡng.
    fn.sample(20, random_state=SEED).to_csv(OUT / "20_ca_am_tinh_gia.csv", index=False)
    pd.DataFrame({"bo_sot": fn[X.columns].mean(), "phat_hien": tp[X.columns].mean()}).to_csv(
        OUT / "so_sanh_am_tinh_gia.csv", index_label="dac_trung")
    rows = []
    for threshold in (0.5, t):
        pred = p >= threshold
        tn, fp, fn_n, tp_n = confusion_matrix(y, pred, labels=[0,1]).ravel()
        rows.append(dict(nguong=threshold, TN=tn, FP=fp, FN=fn_n, TP=tp_n,
                         Recall=recall_score(y,pred), Precision=precision_score(y,pred),
                         xet_nghiem_moi_ca=(tp_n+fp)/tp_n))
    pd.DataFrame(rows).to_csv(OUT / "confusion_validation.csv", index=False)
    frac, mean = calibration_curve(y, p, n_bins=10, strategy="quantile")
    pd.DataFrame({"prob_mean": mean, "positive_fraction": frac}).to_csv(OUT / "calibration_validation.csv", index=False)
    pd.DataFrame([{"n":len(y),"AP":average_precision_score(y,p),"ROC_AUC":roc_auc_score(y,p),
                   "Brier":brier_score_loss(y,p),"threshold":t,
                   "Recall":recall_score(y,p>=t),"Precision":precision_score(y,p>=t)}]).to_csv(
                       OUT/"metrics_validation.csv",index=False)
    # Bảng công suất chính xác đến mọi điểm phân biệt, giữ chung những điểm bằng nhau.
    order = np.argsort(-p, kind="stable")
    scores, labels = p[order], y.to_numpy()[order]
    ends = np.r_[np.flatnonzero(scores[:-1]!=scores[1:]),len(scores)-1]
    found = np.cumsum(labels)[ends]; tested = ends+1
    tab = pd.DataFrame({"threshold":scores[ends],"tested":tested*1000/len(labels),
                        "found":found*1000/len(labels),"missed":(labels.sum()-found)*1000/len(labels),
                        "recall":found/labels.sum()})
    empty = pd.DataFrame([{"threshold":np.nextafter(scores.max(),np.inf),"tested":0.,"found":0.,
                           "missed":labels.mean()*1000,"recall":0.}])
    tab = pd.concat([tab,empty],ignore_index=True)
    best = tab[tab.tested<=200].sort_values(["recall","tested"],ascending=False).head(1)
    best.to_csv(OUT/"budget_200_exact.csv",index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print("Ngân sách 200/1000 (ngưỡng chính xác, không đổi ngưỡng gốc):",best.to_string(index=False))
    print("Đã ghi phân tích validation, không dự đoán hay chấm điểm Test.")

if __name__ == "__main__":
    main()
