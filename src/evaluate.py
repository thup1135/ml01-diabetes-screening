"""Chia dữ liệu và đánh giá dùng chung (giữ đúng cách làm ở Mốc 2)."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             precision_recall_curve, roc_auc_score)
from sklearn.model_selection import train_test_split

SEED = 42
TARGET = "Diabetes_binary"
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "reports" / "results_m3.csv"


def load_splits():
    """Trả về X_train, X_val, y_train, y_val. Test không trả ra để tránh dùng nhầm."""
    df = pd.read_csv(ROOT / "data" / "raw" / "diabetes_raw.csv").drop(columns=["ID"], errors="ignore")
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.40, stratify=y, random_state=SEED)
    X_val, _, y_val, _ = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=SEED)
    return X_train, X_val, y_train, y_val


def evaluate(y_true, y_prob, min_recall=0.80):
    precision, recall, thr = precision_recall_curve(y_true, y_prob)
    precision, recall = precision[:-1], recall[:-1]      # khớp độ dài với thr
    i = np.flatnonzero(recall >= min_recall)
    i = i[np.argmax(precision[i])]
    return {
        "PR_AUC": average_precision_score(y_true, y_prob),
        "ROC_AUC": roc_auc_score(y_true, y_prob),
        "Brier": brier_score_loss(y_true, y_prob),
        "Precision_at_Recall_0.80": precision[i],
        "Actual_Recall": recall[i],
        "Threshold": thr[i],
    }


def bootstrap_ci(y_true, y_prob, n=200):
    """Khoảng tin cậy 95% của PR-AUC trên Validation."""
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    rng = np.random.default_rng(SEED)
    s = []
    for _ in range(n):
        i = rng.integers(0, len(y_true), len(y_true))
        s.append(average_precision_score(y_true[i], y_prob[i]))
    return np.percentile(s, [2.5, 97.5])


def log_result(name, y_true, y_prob, features="21 gốc", params="", seconds=np.nan):
    """Ghi (hoặc ghi đè theo tên mô hình) một dòng vào bảng kết quả chung."""
    lo, hi = bootstrap_ci(y_true, y_prob)
    row = {"model": name, "features": features, **evaluate(y_true, y_prob),
           "PR_AUC_low": lo, "PR_AUC_high": hi, "fit_seconds": seconds, "params": str(params)}
    new = pd.DataFrame([row])
    if RESULTS.exists():
        old = pd.read_csv(RESULTS)
        new = pd.concat([old[old.model != name], new], ignore_index=True)
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(RESULTS, index=False)
    return row
