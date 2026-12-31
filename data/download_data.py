"""Tải & xác minh đúng CDC BRFSS 2015, UCI ID 891; không đưa CSV gốc lên Git.

Chạy ở thư mục gốc: python data/download_data.py
Tải mới khi cần: python data/download_data.py --force
File hiện có sai sẽ bị từ chối; --force tải vào file tạm và xác minh trước khi thay.
"""
from pathlib import Path
import argparse
import hashlib
import numpy as np
import pandas as pd
import requests

URL = "https://archive.ics.uci.edu/static/public/891/data.csv"
OUT = Path(__file__).resolve().parent / "raw" / "diabetes_raw.csv"
TARGET = "Diabetes_binary"
FEATURES = ["HighBP","HighChol","CholCheck","BMI","Smoker","Stroke","HeartDiseaseorAttack",
            "PhysActivity","Fruits","Veggies","HvyAlcoholConsump","AnyHealthcare","NoDocbcCost",
            "GenHlth","MentHlth","PhysHlth","DiffWalk","Sex","Age","Education","Income"]
COLS = [TARGET] + FEATURES
EXPECTED_HASH = "dc49331d01d513539eb4a1a60be271f685f5324aa6f057fe7ebc2f421ac82476"
ORDINAL = {"Age":(1,13),"Education":(1,6),"Income":(1,8),"GenHlth":(1,5)}
NUMERIC = {"BMI":(12,98),"MentHlth":(0,30),"PhysHlth":(0,30)}

def fingerprint(df):
    # Hash theo giá trị và thứ tự dòng, không phụ thuộc định dạng CSV/ID/float.
    return hashlib.sha256(df[COLS].to_numpy(dtype="<i2").tobytes()).hexdigest()

def validate(df, require_exact=True):
    df = df.drop(columns=["ID"], errors="ignore")
    if df.shape != (253680,22) or set(df.columns) != set(COLS):
        raise ValueError(f"Sai phiên bản/schema: {df.shape} (cần 253680 x 22 sau bỏ ID).")
    df = df[COLS]
    if df.isna().any().any():
        raise ValueError("Dữ liệu có giá trị thiếu.")
    for c in COLS:
        lo,hi=ORDINAL.get(c,NUMERIC.get(c,(0,1)))
        s=df[c]
        if not pd.api.types.is_numeric_dtype(s) or not ((s>=lo)&(s<=hi)&(s%1==0)).all():
            raise ValueError(f"Cột {c} vượt miền mã hợp lệ.")
    if df[TARGET].value_counts().to_dict() != {0:218334,1:35346}:
        raise ValueError("Sai số lượng nhãn. Không dùng bản 50/50 hoặc 3 lớp.")
    if int(df.duplicated().sum()) != 24206:
        raise ValueError("Số dòng trùng không khớp phiên bản.")
    h=fingerprint(df)
    if require_exact and h!=EXPECTED_HASH:
        raise ValueError("Thứ tự hoặc giá trị dòng khác bản UCI đã xác minh; không tái sử dụng chỉ số chia cũ.")
    return df.reset_index(drop=True)

def load_validated(path=OUT, download=True, force=False):
    path=Path(path)
    if force or not path.exists():
        if not download:
            raise FileNotFoundError(path)
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix(".part")
        try:
            r=requests.get(URL,timeout=120)
            r.raise_for_status()
            tmp.write_bytes(r.content)
            result=validate(pd.read_csv(tmp))
            tmp.replace(path)
            return result
        finally:
            if tmp.exists(): tmp.unlink()
    return validate(pd.read_csv(path))

def check(df=None):
    if df is None: df=load_validated(download=False)
    print("Shape sau bỏ ID:",df.shape,"| Số đặc trưng:",len(FEATURES))
    print("Nhãn:",df[TARGET].value_counts().to_dict(),"| Dương:",f"{df[TARGET].mean():.2%}")
    print("Thiếu:",int(df.isna().sum().sum()),"| Trùng dư:",int(df.duplicated().sum()))
    print("Fingerprint theo thứ tự dòng:",fingerprint(df))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--force",action="store_true",help="Tải lại từ UCI, xác minh trước khi thay file cũ")
    args=p.parse_args()
    check(load_validated(force=args.force))
