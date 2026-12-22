"""Tải dữ liệu và chia Train / Validation / Test dùng chung cho cả nhóm (Mốc 3).

Cách chia (chốt ở Mốc 2): phân tầng theo nhãn, 60% / 20% / 20%, random_state = 42.
Chạy `python -m src.data_split` từ thư mục gốc repo để tạo file chỉ số các tập.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
TARGET = "Diabetes_binary"
URL = "https://archive.ics.uci.edu/static/public/891/data.csv"   # bản đầy đủ, không cân bằng lại

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "diabetes_raw.csv"
SPLIT_PATH = ROOT / "data" / "split_indices_seed42.npz"


def load_data(path: Path | str = RAW_PATH, download: bool = True) -> pd.DataFrame:
    """Đọc dữ liệu thô (tự tải từ UCI nếu chưa có) và bỏ cột ID."""
    path = Path(path)
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"Chưa có {path}. Chạy `python data/download_data.py` trước.")
        import requests

        path.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(URL, timeout=120)
        r.raise_for_status()
        path.write_bytes(r.content)
    df = pd.read_csv(path)
    return df.drop(columns=["ID"], errors="ignore").reset_index(drop=True)


@dataclass
class Splits:
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series

    @property
    def indices(self) -> dict:
        return {
            "train": self.X_train.index.to_numpy(),
            "val": self.X_val.index.to_numpy(),
            "test": self.X_test.index.to_numpy(),
        }


def get_splits(df: pd.DataFrame, seed: int = SEED) -> Splits:
    """Chia phân tầng 60/20/20. Hàm này xác định (deterministic): cùng dữ liệu và seed cho cùng kết quả."""
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=0.40, stratify=y, random_state=seed
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=seed
    )
    return Splits(X_train, X_val, X_test, y_train, y_val, y_test)


def save_split_indices(splits: Splits, path: Path | str = SPLIT_PATH, seed: int = SEED) -> Path:
    """Lưu chỉ số dòng của ba tập để mọi thành viên dùng đúng cùng một cách chia."""
    idx = splits.indices
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n_rows = len(splits.X_train) + len(splits.X_val) + len(splits.X_test)
    np.savez_compressed(
        path,
        train=idx["train"].astype(np.int32),
        val=idx["val"].astype(np.int32),
        test=idx["test"].astype(np.int32),
        seed=np.array(seed),
        n_rows=np.array(n_rows),
    )
    return path


def load_split_indices(path: Path | str = SPLIT_PATH) -> dict:
    z = np.load(path)
    return {k: z[k] for k in ("train", "val", "test")} | {"seed": int(z["seed"]), "n_rows": int(z["n_rows"])}


def splits_from_indices(df: pd.DataFrame, idx: dict) -> Splits:
    """Dựng lại ba tập từ file chỉ số (giữ nguyên thứ tự dòng)."""
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    parts = {k: (X.iloc[idx[k]], y.iloc[idx[k]]) for k in ("train", "val", "test")}
    return Splits(parts["train"][0], parts["val"][0], parts["test"][0],
                  parts["train"][1], parts["val"][1], parts["test"][1])


def check_saved_indices(df: pd.DataFrame, path: Path | str = SPLIT_PATH, seed: int = SEED) -> bool:
    """Kiểm tra file chỉ số đã lưu khớp với kết quả chia lại từ dữ liệu hiện có."""
    saved = load_split_indices(path)
    fresh = get_splits(df, seed).indices
    return saved["n_rows"] == len(df) and all(np.array_equal(saved[k], fresh[k]) for k in ("train", "val", "test"))


if __name__ == "__main__":
    data = load_data()
    sp = get_splits(data)
    out = save_split_indices(sp)
    print(f"Đã lưu {out}")
    for name, y in [("Train", sp.y_train), ("Val", sp.y_val), ("Test", sp.y_test)]:
        print(f"{name:5s}: n={len(y):,}  tỷ lệ dương={y.mean():.4f}")
