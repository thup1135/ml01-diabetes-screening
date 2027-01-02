"""Đối chiếu RandomizedSearchCV cho ba họ mô hình cây, chỉ sử dụng Train.
Chạy từ thư mục gốc: python -m src.reproduce_randomized_search --model DecisionTree
Không thay bộ đệm CV hay mô hình đã nộp; không đọc validation/test để chấm.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

from .data_split import ROOT, SPLIT_PATH, TARGET, SEED, load_data
from .train_trees import SPACES


def search_train(name, X_train, y_train, n_iter=None):
    # Cùng không gian, seed và 5 fold phân tầng như thực nghiệm đã nộp.
    model, space, budget = SPACES[name]
    search = RandomizedSearchCV(
        clone(model), param_distributions=space,
        n_iter=budget if n_iter is None else n_iter,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED),
        scoring="average_precision", random_state=SEED,
        n_jobs=1, refit=True, return_train_score=False, error_score="raise",
    )
    return search.fit(X_train, y_train)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=SPACES, required=True)
    args = parser.parse_args()
    # Tệp dữ liệu được xác thực trước, lấy đúng chỉ số Train đã khóa.
    df = load_data()
    with np.load(SPLIT_PATH) as saved:
        if int(saved["n_rows"]) != len(df) or int(saved["seed"]) != SEED:
            raise ValueError("Chỉ số chia tập không khớp dữ liệu.")
        train = df.iloc[saved["train"]]
    result = search_train(args.model, train.drop(columns=[TARGET]), train[TARGET])
    out = ROOT / "data" / "processed" / "rscv_moc5"
    out.mkdir(parents=True, exist_ok=True)
    cv = pd.DataFrame(result.cv_results_)
    cv.to_csv(out / f"{args.model}.csv", index=False)
    print("Cấu hình tốt nhất:", result.best_params_)
    print("AP CV:", result.best_score_, "SD:", cv.loc[result.best_index_, "std_test_score"])
    print("Lưu riêng:", out, "Không thay đổi kết quả Validation hay Test đã nộp.")


if __name__ == "__main__":
    main()
