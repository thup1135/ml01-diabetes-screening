"""Đặc trưng mới. Đều tính theo từng dòng nên không gây rò rỉ."""
import pandas as pd

GROUPS = ["benh_nen", "bmi_who", "ngay_om"]


def add_features(X, groups=()):
    X = X.copy()
    if "benh_nen" in groups:
        X["SoBenhNen"] = X[["HighBP", "HighChol", "Stroke", "HeartDiseaseorAttack"]].sum(axis=1)
    if "bmi_who" in groups:
        X["NhomBMI"] = pd.cut(X["BMI"], [0, 18.5, 25, 30, 35, 40, 999],
                              right=False, labels=False).astype(int)
    if "ngay_om" in groups:
        for c in ["MentHlth", "PhysHlth"]:
            X[c + "_nhom"] = (X[c] > 0).astype(int) + (X[c] == 30).astype(int)  # 0 / 1-29 / 30
    return X
