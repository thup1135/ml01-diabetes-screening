"""Tai dataset CDC Diabetes Health Indicators (UCI ID 891) va kiem tra nhanh.

Chay:  python data/download_data.py
Ket qua: data/raw/diabetes_raw.csv  (khong dua len Git)

Nguon : UCI ML Repository - CDC BRFSS 2015, DOI 10.24432/C53919
Trang : https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators
Ban day du, KHONG can bang lai (khong dung ban 50/50).
Du phong: Kaggle alexteboul/diabetes-health-indicators-dataset, file
diabetes_binary_health_indicators_BRFSS2015.csv -> dat vao data/raw/ va doi
ten thanh diabetes_raw.csv.
"""
from pathlib import Path
import sys
import pandas as pd
import requests

URL = "https://archive.ics.uci.edu/static/public/891/data.csv"
OUT = Path(__file__).resolve().parent / "raw" / "diabetes_raw.csv"
TARGET = "Diabetes_binary"


def download() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        print(f"Da co {OUT}, bo qua buoc tai.")
        return
    print(f"Dang tai {URL} ...")
    r = requests.get(URL, timeout=120)
    r.raise_for_status()
    OUT.write_bytes(r.content)
    print(f"Da luu {OUT} ({len(r.content)/1e6:.1f} MB)")


def check() -> None:
    df = pd.read_csv(OUT)
    print("\n=== KIEM TRA SAU KHI TAI (dien vao muc 4 cua de xuat) ===")
    print("Kich thuoc (dong, cot):", df.shape, "(ky vong 253680 dong)")
    print("Cac cot:", list(df.columns))
    has_id = "ID" in df.columns
    feats = df.drop(columns=["ID"], errors="ignore")
    print("Co cot ID:", has_id, "-> phai bo cot nay")
    print("Ty le lop duong:", round(feats[TARGET].mean() * 100, 2), "% (ky vong ~13,9%)")
    print("So gia tri thieu:", int(feats.isna().sum().sum()), "(ky vong 0)")
    print("So dong trung khi bo ID:", int(feats.duplicated().sum()), "(ky vong 24206)")
    print("So dac trung (khong tinh nhan):", feats.shape[1] - 1, "(ky vong 21)")
    print("\nBMI:\n", feats["BMI"].describe())
    print("\nMentHlth / PhysHlth - 5 gia tri pho bien nhat:")
    for c in ("MentHlth", "PhysHlth"):
        print(c, feats[c].value_counts().head(5).to_dict())


if __name__ == "__main__":
    try:
        download()
    except Exception as e:  # noqa: BLE001
        print("Khong tai duoc tu UCI:", e)
        print("Dung dataset du phong tren Kaggle (xem docstring).")
        if not OUT.exists():
            sys.exit(1)
    check()
