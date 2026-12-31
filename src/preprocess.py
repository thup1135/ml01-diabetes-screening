"""Tiền xử lý và tạo đặc trưng cho ML01 (Mốc 3).

Mọi phép biến đổi "học" từ dữ liệu (phân vị chặn BMI, chuẩn hóa) đều nằm trong Pipeline,
nên chỉ được khớp (fit) trên tập huấn luyện của từng lần gọi: không rò rỉ sang Validation/Test.
"""
from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42

# ---- Phân loại 21 đặc trưng gốc (theo từ điển dữ liệu) ----
BINARY = ["HighBP", "HighChol", "CholCheck", "Smoker", "Stroke", "HeartDiseaseorAttack", "PhysActivity",
          "Fruits", "Veggies", "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "DiffWalk", "Sex"]
ORDINAL = ["GenHlth", "Age", "Education", "Income"]
NUMERIC = ["BMI", "MentHlth", "PhysHlth"]
RAW_FEATURES = BINARY + ORDINAL + NUMERIC

# Cột được chuẩn hóa (biến số và biến thứ bậc); biến nhị phân/dummy giữ nguyên 0/1.
SCALE_COLS = set(NUMERIC + ORDINAL + ["age_x_bmi", "age_sq", "n_conditions", "lifestyle_score"])

# Các cờ tạo đặc trưng của FeatureBuilder
FEATURE_FLAGS = ["clip_bmi", "bmi_group", "n_conditions", "lifestyle", "age_x_bmi", "age_sq", "mh_ph_groups"]


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Tạo đặc trưng mới từ 21 cột gốc. Mỗi cờ bật một nhóm đặc trưng.

    clip_bmi      : chặn BMI theo phân vị 1% và 99% (phân vị học trên tập fit).
    bmi_group     : nhóm BMI theo WHO, 5 biến giả (chuẩn tham chiếu là 18,5–24,9).
    n_conditions  : số bệnh nền = HighBP + HighChol + Stroke + HeartDiseaseorAttack.
    lifestyle     : điểm lối sống 0–5 (càng cao càng lành mạnh) = PhysActivity + Fruits + Veggies
                    + (1 - Smoker) + (1 - HvyAlcoholConsump).
    age_x_bmi     : tương tác tuổi × BMI (Age là mã nhóm tuổi 1–13).
    age_sq        : (Age - 7)^2, bắt quan hệ cong của tuổi (đỉnh ở nhóm tuổi cao rồi giảm).
    mh_ph_groups  : cờ MentHlth/PhysHlth bằng 0 và bằng 30 ngày (bước nhảy ở 30 ngày).
    drop_cols     : danh sách cột bị loại.
    """

    def __init__(self, clip_bmi=False, bmi_group=False, n_conditions=False, lifestyle=False,
                 age_x_bmi=False, age_sq=False, mh_ph_groups=False, drop_cols=()):
        self.clip_bmi = clip_bmi
        self.bmi_group = bmi_group
        self.n_conditions = n_conditions
        self.lifestyle = lifestyle
        self.age_x_bmi = age_x_bmi
        self.age_sq = age_sq
        self.mh_ph_groups = mh_ph_groups
        self.drop_cols = drop_cols

    def fit(self, X, y=None):
        if self.clip_bmi:
            self.bmi_lo_, self.bmi_hi_ = np.quantile(X["BMI"].to_numpy(dtype=float), [0.01, 0.99])
        return self

    def transform(self, X):
        X = X.copy()
        bmi_raw = X["BMI"].astype(float)
        if self.clip_bmi:
            X["BMI"] = bmi_raw.clip(self.bmi_lo_, self.bmi_hi_)
        if self.bmi_group:
            X["bmi_under"] = (bmi_raw < 18.5).astype(int)
            X["bmi_over"] = ((bmi_raw >= 25) & (bmi_raw < 30)).astype(int)
            X["bmi_ob1"] = ((bmi_raw >= 30) & (bmi_raw < 35)).astype(int)
            X["bmi_ob2"] = ((bmi_raw >= 35) & (bmi_raw < 40)).astype(int)
            X["bmi_ob3"] = (bmi_raw >= 40).astype(int)
        if self.n_conditions:
            X["n_conditions"] = X["HighBP"] + X["HighChol"] + X["Stroke"] + X["HeartDiseaseorAttack"]
        if self.lifestyle:
            X["lifestyle_score"] = (X["PhysActivity"] + X["Fruits"] + X["Veggies"]
                                    + (1 - X["Smoker"]) + (1 - X["HvyAlcoholConsump"]))
        if self.age_x_bmi:
            X["age_x_bmi"] = X["Age"] * X["BMI"]
        if self.age_sq:
            X["age_sq"] = (X["Age"] - 7) ** 2
        if self.mh_ph_groups:
            X["mh_zero"] = (X["MentHlth"] == 0).astype(int)
            X["mh_30"] = (X["MentHlth"] == 30).astype(int)
            X["ph_zero"] = (X["PhysHlth"] == 0).astype(int)
            X["ph_30"] = (X["PhysHlth"] == 30).astype(int)
        if len(self.drop_cols) > 0:
            X = X.drop(columns=list(self.drop_cols))
        return X


def _cols_to_scale(X: pd.DataFrame):
    return [c for c in X.columns if c in SCALE_COLS]


def build_pipeline(clf, **feature_kwargs) -> Pipeline:
    """FeatureBuilder -> chuẩn hóa (biến số/thứ bậc) -> mô hình."""
    return Pipeline([
        ("fe", FeatureBuilder(**feature_kwargs)),
        ("ct", ColumnTransformer([("scale", StandardScaler(), _cols_to_scale)],
                                 remainder="passthrough", verbose_feature_names_out=False)),
        ("clf", clf),
    ])


# ---- Logistic Regression: tương thích scikit-learn cũ (C, penalty) và mới >= 1.10 (alpha, l1_ratio) ----
_NEW_API = "alpha" in inspect.signature(LogisticRegression.__init__).parameters


def make_logreg(C: float = 1.0, l1: bool = False, class_weight=None, max_iter: int = 2000) -> LogisticRegression:
    """Logistic Regression. C là nghịch đảo độ mạnh điều chuẩn (cách gọi quen thuộc); l1=True dùng phạt L1.

    - scikit-learn >= 1.10: dùng alpha = 1/C và l1_ratio (0 = L2, 1 = L1), giữ liblinear để tái lập Mốc 3.
    - scikit-learn cũ hơn: dùng C và penalty với solver liblinear.
    """
    if _NEW_API:
        return LogisticRegression(alpha=1.0 / C, l1_ratio=1.0 if l1 else 0.0, solver="liblinear",
                                  class_weight=class_weight, max_iter=max_iter, random_state=SEED)
    return LogisticRegression(C=C, penalty="l1" if l1 else "l2", solver="liblinear",
                              class_weight=class_weight, max_iter=max_iter, random_state=SEED)


class _InverseC:
    """Giữ cùng dãy C của Mốc 3 khi scikit-learn chuyển sang alpha."""

    def rvs(self, random_state=None):
        return 1.0 / loguniform(1e-4, 1e2).rvs(random_state=random_state)


def logreg_search_space() -> dict:
    """Không gian tìm kiếm: C từ 1e-4 đến 1e2 (log-uniform), L1 hoặc L2, có/không class_weight."""
    if _NEW_API:
        return {"clf__alpha": _InverseC(), "clf__l1_ratio": [1.0, 0.0],
                "clf__class_weight": [None, "balanced"]}
    return {"clf__C": loguniform(1e-4, 1e2), "clf__penalty": ["l1", "l2"],
            "clf__class_weight": [None, "balanced"]}


def describe_params(params: dict) -> dict:
    """Đổi tham số tìm được về dạng dễ đọc: C, penalty, class_weight."""
    if "clf__alpha" in params:
        return {"C": float(round(1.0 / params["clf__alpha"], 5)),
                "penalty": "l1" if params["clf__l1_ratio"] == 1.0 else "l2",
                "class_weight": params["clf__class_weight"]}
    return {"C": float(round(params["clf__C"], 5)), "penalty": params["clf__penalty"],
            "class_weight": params["clf__class_weight"]}
