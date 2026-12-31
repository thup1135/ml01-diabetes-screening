"""Mốc 4: huấn luyện mô hình cuối, đánh giá Test, phân tích lỗi, lưu mô hình.

Mặc định chỉ huấn luyện Train/Validation: python -m src.final_eval --model-only
Test cũ đã được mở; chỉ tái lập có phê duyệt, ghi riêng chứ không thay lịch sử.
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


def main(model_only=True, protocol_note=""):
    # Lịch sử Test đã có kết quả, không được gọi lại mặc định.
    # Chỉ chạy tái lập nếu giảng viên đã duyệt, không dùng để chọn mô hình.
    out = OUT if model_only else ROOT / "reports" / "test_recheck"
    if not model_only:
        if not protocol_note.strip():
            raise ValueError("Cần ghi phương án tái lập Test đã được giảng viên duyệt.")
        out.mkdir(parents=True, exist_ok=True)
        marker = out / "test_audit_marker.txt"
        # Tạo độc quyền để ngăn vô tình chạy lại trong cùng bản sao.
        with marker.open("x", encoding="utf-8") as f:
            f.write(protocol_note + "\n")
    out.mkdir(parents=True, exist_ok=True)
    MODEL.parent.mkdir(exist_ok=True)
    df = load_data()
    if not check_saved_indices(df):
        raise ValueError("Dữ liệu không khớp chỉ số Mốc 2. Kiểm tra phiên bản và thứ tự dòng.")
    s = get_splits(df)
    X_tr, y_tr = s.X_train, s.y_train

    if model_only:
        hgb = HistGradientBoostingClassifier(**HGB).fit(X_tr, y_tr)
        pv = hgb.predict_proba(s.X_val)[:, 1]
        thr = float(evaluate(s.y_val, pv)["Threshold"])
        joblib.dump(dict(model=hgb, threshold=thr, columns=list(X_tr.columns),
                         reference=X_tr.median().to_dict(), sklearn=sklearn.__version__), MODEL)
        print("Đã lưu", MODEL)
        return
    # Tái lập Test bằng mô hình HistGB đã lưu, không thay mô hình và ngưỡng cũ.
    bundle = joblib.load(MODEL)
    hgb = bundle["model"]
    pv = hgb.predict_proba(s.X_val)[:, 1]
    thr = float(bundle["threshold"])
    if not np.isclose(thr, evaluate(s.y_val, pv)["Threshold"], rtol=0, atol=1e-12):
        raise ValueError("Mô hình/ngưỡng không khớp validation; dừng trước Test.")


    lr = build_pipeline(make_logreg(C=1.0), **LR_FEATS).fit(X_tr, y_tr)
    dummy = DummyClassifier(strategy="prior").fit(X_tr, y_tr)
    models = {"HistGB (chọn)": lambda X: hgb.predict_proba(X)[:, 1],
              "Logistic Regression": lambda X: lr.predict_proba(X)[:, 1],
              "Luật BMI>=25 & tuổi>=45": rule,
              "Dummy": lambda X: dummy.predict_proba(X)[:, 1]}

    # Chốt toàn bộ ngưỡng trên Validation TRƯỚC khi dự đoán Test.
    thresholds = {name: 0.5 if name.startswith("Luật") else evaluate(s.y_val, f(s.X_val))["Threshold"]
                  for name, f in models.items()}
    thresholds["HistGB (chọn)"] = thr
    rows = []
    test_scores = {}
    for name, f in models.items():
        p = f(s.X_test)
        test_scores[name] = p
        # Ngưỡng luôn chọn trên Validation
        thr = thresholds[name]
        pred = p >= thr
        low, high = bootstrap_ci(s.y_test, p)
        rows.append(dict(mo_hinh=name, PR_AUC=average_precision_score(s.y_test, p),
                         PR_AUC_low=low, PR_AUC_high=high,
                         ROC_AUC=roc_auc_score(s.y_test, p), Brier=brier_score_loss(s.y_test, p),
                         Recall=recall_score(s.y_test, pred),
                         Precision=precision_score(s.y_test, pred), nguong=thr))
    res = pd.DataFrame(rows)
    res.to_csv(out / "so_sanh_test.csv", index=False)
    print(res.round(4).to_string(index=False))

    thr = float(res.nguong.iloc[0])
    p = test_scores["HistGB (chọn)"]
    # Phân tích nhóm và 20 FN nằm trong src.validation_audit (Validation).

    # Bảng ngưỡng trên 1.000 người (tính trên Validation vì dùng để CHỌN ngưỡng)
    pv, yv = hgb.predict_proba(s.X_val)[:, 1], s.y_val.to_numpy()
    table = [dict(nguong=t, xet_nghiem=1000 * (pv >= t).mean(),
                  tim_duoc=1000 * ((pv >= t) & (yv == 1)).mean(),
                  bo_sot=1000 * ((pv < t) & (yv == 1)).mean())
             for t in np.round(np.arange(0.02, 0.601, 0.01), 2)]
    pd.DataFrame(table).to_csv(out / "bang_nguong.csv", index=False)

    plot_test(s.y_test, p, thr, out)


def plot_test(y, p, threshold, out=OUT):
    """Vẽ hai biểu đồ với ngưỡng đã khóa trên validation."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, t in zip(axes, [0.5, threshold]):
        ConfusionMatrixDisplay.from_predictions(
            y, p >= t, ax=ax, colorbar=False, values_format="d",
            display_labels=["Âm", "Dương"], cmap="Blues")
        ax.set(title=f"Ngưỡng {t:.4f}", xlabel="Dự đoán", ylabel="Nhãn thực tế")
    fig.savefig(out / "confusion_test.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    CalibrationDisplay.from_predictions(
        y, p, n_bins=10, strategy="quantile", name="HistGB", ax=ax, ref_line=False)
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Hiệu chỉnh hoàn hảo")
    ax.set(title=f"HistGB trên Test • Brier = {brier_score_loss(y, p):.4f}",
           xlabel="Xác suất dự báo trung bình", ylabel="Tỷ lệ dương quan sát",
           xlim=(0, 0.7), ylim=(0, 0.7))
    ax.legend()
    fig.savefig(out / "calibration_test.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-only", action="store_true", help="Tạo demo, không đánh giá Test")
    parser.add_argument("--evaluate-test", action="store_true", help="Tái lập Test cũ (cần phê duyệt), không phải test mới")
    parser.add_argument("--protocol-note", default="", help="Ghi rõ phê duyệt của giảng viên")
    args = parser.parse_args()
    if args.model_only and args.evaluate_test:
        parser.error("Chỉ chọn một chế độ.")
    main(model_only=not args.evaluate_test, protocol_note=args.protocol_note)
