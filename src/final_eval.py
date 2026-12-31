"""Mốc 4: huấn luyện mô hình cuối, đánh giá Test, phân tích lỗi, lưu mô hình.

Chạy từ thư mục gốc:  python -m src.final_eval
Cấu hình và ngưỡng đã cố định từ Train/Validation (Mốc 3). Không sửa chúng theo kết quả Test.
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibrationDisplay
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score,
                             brier_score_loss, precision_score, recall_score, roc_auc_score)

from .data_split import ROOT, check_saved_indices, get_splits, load_data
from .evaluate import bootstrap_ci, evaluate
from .preprocess import build_pipeline, make_logreg

OUT = ROOT / "reports" / "final"
MODEL = ROOT / "models" / "final_model.joblib"
HGB = dict(min_samples_leaf=300, max_leaf_nodes=15, max_iter=600, learning_rate=0.05,
           l2_regularization=1.0, class_weight=None, early_stopping=True, random_state=42)
LR_FEATS = dict(clip_bmi=True, bmi_group=True, age_x_bmi=True, age_sq=True,
                drop_cols=("AnyHealthcare", "NoDocbcCost"))


def rule(X):
    return ((X["BMI"] >= 25) & (X["Age"] >= 6)).astype(float).to_numpy()


def main(model_only=False):
    OUT.mkdir(parents=True, exist_ok=True)
    MODEL.parent.mkdir(exist_ok=True)
    df = load_data()
    if not check_saved_indices(df):
        raise ValueError("Dữ liệu không khớp chỉ số Mốc 2. Kiểm tra phiên bản và thứ tự dòng.")
    s = get_splits(df)
    X_tr, y_tr = s.X_train, s.y_train

    hgb = HistGradientBoostingClassifier(**HGB).fit(X_tr, y_tr)
    pv = hgb.predict_proba(s.X_val)[:, 1]
    thr = float(evaluate(s.y_val, pv)["Threshold"])
    joblib.dump(dict(model=hgb, threshold=thr, columns=list(X_tr.columns),
                     reference=X_tr.median().to_dict(), sklearn=sklearn.__version__), MODEL)
    print("Đã lưu", MODEL)
    if model_only:
        return

    lr = build_pipeline(make_logreg(C=1.0), **LR_FEATS).fit(X_tr, y_tr)
    dummy = DummyClassifier(strategy="prior").fit(X_tr, y_tr)
    models = {"HistGB (chọn)": lambda X: hgb.predict_proba(X)[:, 1],
              "Logistic Regression": lambda X: lr.predict_proba(X)[:, 1],
              "Luật BMI>=25 & tuổi>=45": rule,
              "Dummy": lambda X: dummy.predict_proba(X)[:, 1]}

    rows = []
    for name, f in models.items():
        p_val, p = f(s.X_val), f(s.X_test)
        # Ngưỡng luôn chọn trên Validation
        thr = 0.5 if name.startswith("Luật") else evaluate(s.y_val, p_val)["Threshold"]
        pred = p >= thr
        low, high = bootstrap_ci(s.y_test, p)
        rows.append(dict(mo_hinh=name, PR_AUC=average_precision_score(s.y_test, p),
                         PR_AUC_low=low, PR_AUC_high=high,
                         ROC_AUC=roc_auc_score(s.y_test, p), Brier=brier_score_loss(s.y_test, p),
                         Recall=recall_score(s.y_test, pred),
                         Precision=precision_score(s.y_test, pred), nguong=thr))
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "so_sanh_test.csv", index=False)
    print(res.round(4).to_string(index=False))

    thr = float(res.nguong.iloc[0])
    p = hgb.predict_proba(s.X_test)[:, 1]
    d = s.X_test.assign(y=s.y_test, p=p, pred=p >= thr)
    pos = d[d.y == 1]
    for col in ["Sex", "Age"]:
        pos.groupby(col).pred.agg(Recall="mean", so_ca="size").reset_index().to_csv(
            OUT / f"recall_theo_{col}.csv", index=False)
    pos.groupby(pos.pred.map({False: "bo_sot", True: "phat_hien"}))[list(s.X_test.columns)] \
        .mean().T.to_csv(OUT / "so_sanh_am_tinh_gia.csv")
    fn = pos[~pos.pred]
    fn.sample(min(20, len(fn)), random_state=42).to_csv(OUT / "20_ca_am_tinh_gia.csv", index=False)

    # Bảng ngưỡng trên 1.000 người (tính trên Validation vì dùng để CHỌN ngưỡng)
    pv, yv = hgb.predict_proba(s.X_val)[:, 1], s.y_val.to_numpy()
    table = [dict(nguong=t, xet_nghiem=1000 * (pv >= t).mean(),
                  tim_duoc=1000 * ((pv >= t) & (yv == 1)).mean(),
                  bo_sot=1000 * ((pv < t) & (yv == 1)).mean())
             for t in np.round(np.arange(0.02, 0.601, 0.01), 2)]
    pd.DataFrame(table).to_csv(OUT / "bang_nguong.csv", index=False)

    plot_test(s.y_test, p, thr)


def plot_test(y, p, threshold):
    """Vẽ hai biểu đồ với ngưỡng đã khóa trên validation."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, t in zip(axes, [0.5, threshold]):
        ConfusionMatrixDisplay.from_predictions(
            y, p >= t, ax=ax, colorbar=False, values_format="d",
            display_labels=["Âm", "Dương"], cmap="Blues")
        ax.set(title=f"Ngưỡng {t:.4f}", xlabel="Dự đoán", ylabel="Nhãn thực tế")
    fig.savefig(OUT / "confusion_test.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    CalibrationDisplay.from_predictions(
        y, p, n_bins=10, strategy="quantile", name="HistGB", ax=ax, ref_line=False)
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Hiệu chỉnh hoàn hảo")
    ax.set(title=f"HistGB trên Test • Brier = {brier_score_loss(y, p):.4f}",
           xlabel="Xác suất dự báo trung bình", ylabel="Tỷ lệ dương quan sát",
           xlim=(0, 0.7), ylim=(0, 0.7))
    ax.legend()
    fig.savefig(OUT / "calibration_test.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-only", action="store_true", help="Tạo demo, không đánh giá Test")
    main(parser.parse_args().model_only)
