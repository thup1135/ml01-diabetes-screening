"""Tinh chỉnh Decision Tree, Random Forest, HistGradientBoosting: random search, CV 5-fold chỉ trên Train.

Điểm của từng (tổ hợp, fold) được lưu vào data/processed/ (không đưa lên Git) để chạy bị ngắt thì chạy tiếp.
Muốn tính lại từ đầu: xóa thư mục data/processed/.
"""
import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import ParameterSampler, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

from .evaluate import ROOT, SEED

CACHE = ROOT / "data" / "processed"
N_FOLDS = 5

# tên: (mô hình, không gian tìm kiếm, số tổ hợp thử)
SPACES = {
    "DecisionTree": (
        DecisionTreeClassifier(random_state=SEED),
        {"max_depth": [4, 6, 8, 10, 12], "min_samples_leaf": [20, 50, 100, 200, 500],
         "criterion": ["gini", "entropy"], "class_weight": [None, "balanced"]},
        20,
    ),
    "RandomForest": (
        RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1),
        {"max_depth": [8, 12, 16, None], "min_samples_leaf": [20, 50, 100, 200],
         "max_features": ["sqrt", 0.3, 0.5], "class_weight": [None, "balanced"]},
        8,
    ),
    "HistGradientBoosting": (
        HistGradientBoostingClassifier(random_state=SEED, early_stopping=True),
        {"learning_rate": [0.02, 0.05, 0.1], "max_leaf_nodes": [15, 31, 63],
         "min_samples_leaf": [20, 100, 300], "l2_regularization": [0, 0.1, 1.0],
         "max_iter": [300, 600], "class_weight": [None, "balanced"]},
        20,
    ),
}


def tune(name, X, y):
    """Trả về (mô hình đã fit trên toàn Train, thông tin tìm kiếm)."""
    model, space, n_iter = SPACES[name]
    # Khóa bộ đệm bằng đúng giá trị/thứ tự Train, thư viện, mô hình và cấu hình CV.
    key = hashlib.sha256()
    key.update(pd.util.hash_pandas_object(X, index=True).to_numpy().tobytes())
    key.update(pd.util.hash_pandas_object(y, index=True).to_numpy().tobytes())
    key.update(repr((list(X.columns), list(X.dtypes), sklearn.__version__, pd.__version__,
                     model.get_params(), space, n_iter, N_FOLDS, SEED)).encode())
    cache = CACHE / key.hexdigest()
    cache.mkdir(parents=True, exist_ok=True)
    log = cache / f"cv_{name}.json"
    done = json.loads(log.read_text()) if log.exists() else {}
    folds = list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(X, y))
    results = []
    for params in ParameterSampler(space, n_iter, random_state=SEED):
        scores, secs = [], 0.0
        for k, (tr, te) in enumerate(folds):
            key = f"{json.dumps(params, sort_keys=True)}|{k}"
            if key not in done:
                t = time.time()
                m = clone(model).set_params(**params).fit(X.iloc[tr], y.iloc[tr])
                s = average_precision_score(y.iloc[te], m.predict_proba(X.iloc[te])[:, 1])
                done[key] = [float(s), time.time() - t]
                log.write_text(json.dumps(done))
            scores.append(done[key][0])
            secs += done[key][1]
        results.append((float(np.mean(scores)), float(np.std(scores)), params, secs))
    mean, std, params, _ = max(results, key=lambda r: r[0])

    tag = hashlib.md5(json.dumps(params, sort_keys=True).encode()).hexdigest()[:8]
    path = cache / f"best_{name}_{tag}.joblib"
    if path.exists():
        best, refit = joblib.load(path)
    else:
        t = time.time()
        best = clone(model).set_params(**params).fit(X, y)
        refit = time.time() - t
        joblib.dump((best, refit), path)
    info = {"cv_mean": mean, "cv_std": std, "params": params, "n_iter": n_iter,
            "seconds": sum(r[3] for r in results) + refit}
    return best, info
