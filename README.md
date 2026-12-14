# ML01 - Sang loc nguy co tieu duong tu khao sat suc khoe cong dong

Hoc phan Hoc may. Bai toan phan loai nhi phan mat can bang lop tren
CDC Diabetes Health Indicators (UCI ID 891, BRFSS 2015, DOI 10.24432/C53919).

## Cai dat
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Tai du lieu
```bash
python data/download_data.py
```
Du lieu luu o `data/raw/` (khong dua len Git). Neu khong tai duoc tu UCI, dung
ban du phong tren Kaggle (xem `data/download_data.py`).

## Cau truc
- `data/` script tai + `data_dictionary.csv`
- `notebooks/` 01_eda, 02_features, 03_models, 04_error_analysis
- `src/` ham tien xu ly, dac trung, huan luyen, danh gia
- `models/` mo hinh da huan luyen (joblib) hoac link tai
- `app/` ung dung Streamlit
- `reports/` bao cao, slide, hinh anh

## Tien do
- [x] Moc 1 (Tuan 1): de xuat, tai du lieu, tu dien du lieu, phan cong, kho Git
- [ ] Moc 2 (Tuan 2): EDA, ke hoach tien xu ly, cach chia du lieu, chi so
- [ ] Moc 3 (Tuan 3): baseline + >= 3 mo hinh
- [ ] Moc 4 (Tuan 4): mo hinh cuoi, test, phan tich loi, demo

## Nhom
| Thanh vien | MSSV | Phan cong |
|---|---|---|
| Huỳnh Như Ý  | [MSSV] | |
| Phạm Thị Anh Thư  | [MSSV] |

## Khai bao dung AI
Nhom dung cong cu AI ho tro hoc va viet ma; se khai bao day du trong bao cao.

## Luu y
Mo hinh chi ho tro sang loc, khong thay the chan doan y khoa; du lieu tu khai,
Hoa Ky 2015, chua kiem dinh tren nguoi Viet Nam.
