# ML01 - Sàng lọc nguy cơ tiểu đường từ khảo sát sức khỏe cộng đồng

Học phần Học máy. Bài toán phân loại nhị phân mất cân bằng lớp trên
CDC Diabetes Health Indicators (UCI ID 891, BRFSS 2015, DOI 10.24432/C53919).

## Cài đặt

Yêu cầu: Python 3.10 - 3.13 và Git.

```bash
git clone <link-kho-git> && cd <ten-thu-muc>
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` hiện chỉ cài các thư viện đủ cho Mốc 2. Các thư viện của
Mốc 3 - 4 (`joblib`, `shap`, `streamlit`, `imbalanced-learn`) đang được
comment sẵn trong file, bỏ dấu `#` khi cần.

## Tải dữ liệu

```bash
python data/download_data.py
```

Script tải bản đầy đủ (253.680 dòng, **không** cân bằng lại) về
`data/raw/diabetes_raw.csv` (không đưa lên Git) rồi in ra các số kiểm tra:
21 đặc trưng, 0 giá trị thiếu, tỷ lệ lớp dương ≈ 13,9%, 24.206 dòng trùng
khi bỏ cột ID. Nếu không tải được từ UCI, dùng bản dự phòng trên Kaggle
(`alexteboul/diabetes-health-indicators-dataset`, file
`diabetes_binary_health_indicators_BRFSS2015.csv`), đặt vào `data/raw/` và đổi
tên thành `diabetes_raw.csv`.

## Chạy notebook (Mốc 2)

Mở Jupyter từ thư mục gốc của dự án:

```bash
jupyter lab
```

Chạy lần lượt, mỗi notebook bằng **Restart & Run All**:

| Thứ tự | Notebook | Nội dung | Đầu ra |
|---|---|---|---|
| 1 | `notebooks/01_eda_preprocessing_nhuy.ipynb` | Tổng quan dữ liệu, EDA, tương quan Spearman, chất lượng dữ liệu, kế hoạch tiền xử lý | Hình trong `reports/figures/` |
| 2 | `notebooks/02_split_metrics_anhthu.ipynb` | Chia Train/Val/Test và hàm chỉ số đánh giá | Kích thước và tỷ lệ lớp dương của từng tập |

Cả hai notebook tự tìm thư mục gốc (thư mục chứa `data/`) và đọc
`data/raw/diabetes_raw.csv`, nên chạy được từ thư mục gốc hoặc từ `notebooks/`.
Notebook 01 tự tải dữ liệu nếu chưa có file.

Quy ước Mốc 2:
- Chia **stratified** 60% / 20% / 20% (Train / Validation / Test), `random_state=42`.
  Kết quả kỳ vọng: 152.208 / 50.736 / 50.736 dòng, tỷ lệ lớp dương 0,1393 ở cả ba tập.
- Mọi phép học tham số (phân vị chặn BMI, chuẩn hóa) chỉ `fit` trên Train.
  Tập Test không dùng cho tới Mốc 4.
- Chỉ số chính: PR-AUC, Precision tại Recall ≥ 0,80, ROC-AUC, Brier.

## Cấu trúc

- `data/` script tải dữ liệu + `data_dictionary.csv` (từ điển 21 đặc trưng)
- `notebooks/` 01_eda_preprocessing, 02_split_metrics (Mốc 3 thêm notebook mô hình)
- `src/` hàm tiền xử lý, đặc trưng, huấn luyện, đánh giá
- `models/` mô hình đã huấn luyện (joblib) hoặc link tải
- `app/` ứng dụng Streamlit
- `reports/` báo cáo, slide, `figures/`

## Tiến độ

- [x] Mốc 1 (Tuần 1): đề xuất, tải dữ liệu, từ điển dữ liệu, phân công, kho Git
- [x] Mốc 2 (Tuần 2): EDA, kế hoạch tiền xử lý, cách chia dữ liệu và lý do, chỉ số đánh giá
- [ ] Mốc 3 (Tuần 3): baseline + ≥ 3 mô hình, kết quả trên Validation, 5 slide
- [ ] Mốc 4 (Tuần 4): mô hình cuối, kết quả Test, phân tích lỗi, demo
- [ ] Mốc 5 (Tuần thi): nộp đủ sản phẩm, thuyết trình và vấn đáp

## Nhóm

| Thành viên | MSSV | Phân công |
|---|---|---|
| Huỳnh Như Ý | [MSSV] | EDA, chất lượng dữ liệu, kế hoạch tiền xử lý (Mục 1, 2, 3 notebook 01) |
| Phạm Thị Anh Thư | [MSSV] | Chia dữ liệu và chỉ số đánh giá (notebook 02) |

## Khai báo dùng AI

Nhóm dùng công cụ AI hỗ trợ học và viết mã; sẽ khai báo đầy đủ trong báo cáo.

## Lưu ý

Mô hình chỉ hỗ trợ sàng lọc, không thay thế chẩn đoán y khoa; dữ liệu tự khai,
Hoa Kỳ 2015, chưa kiểm định trên người Việt Nam.
