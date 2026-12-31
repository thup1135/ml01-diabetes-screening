"""Nhập bản BRFSS đầy đủ từ ZIP của nhóm, không giải nén các tệp khác."""
import argparse
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from .data_split import RAW_PATH, check_saved_indices
from data.download_data import validate


def import_zip(path):
    names = {"diabetes_raw.csv", "diabetes_binary_health_indicators_BRFSS2015.csv"}
    with ZipFile(path) as archive:
        matches = [f for f in archive.infolist() if Path(f.filename).name in names]
        if len(matches) != 1 or matches[0].file_size > 100_000_000:
            raise ValueError("Cần đúng một CSV BRFSS đầy đủ, tối đa 100 MB.")
        with archive.open(matches[0]) as stream:
            df = pd.read_csv(stream).drop(columns=["ID"], errors="ignore")
    df = validate(df)
    if not check_saved_indices(df):
        raise ValueError("Chỉ số chia không khớp Mốc 2.")
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW_PATH, index=False, mode="x")
    print("Đã nhập", RAW_PATH)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip_path", type=Path)
    import_zip(parser.parse_args().zip_path)
