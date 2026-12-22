# ML01 - Sàng lọc nguy cơ tiểu đường từ khảo sát sức khỏe cộng đồng

Học phần Học máy. Bài toán phân loại nhị phân mất cân bằng lớp trên
**CDC Diabetes Health Indicators** (UCI ID 891, BRFSS 2015, DOI 10.24432/C53919
— `253.680` dòng, `21` đặc trưng đầu vào, nhãn `Diabetes_binary` với tỷ lệ lớp
dương ~`13,93%`).

## Cài đặt

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m ipykernel install --user --name ml01-d --display-name "Python 3 (.venv Drive D)"
```

Trên macOS/Linux: kích hoạt môi trường ảo bằng `source .venv/bin/activate`.

## Tải dữ liệu

```powershell
python data/download_data.py
```

Dữ liệu lưu ở `data/raw/diabetes_raw.csv` (không đưa lên Git). Nếu không tải được
từ UCI, dùng bản dự phòng trên Kaggle (xem `data/download_data.py`).

## Chạy nhanh kiểm tra

Chạy notebook ghép `01_eda_final.ipynb` (Mục 1–3 của Như Ý, Mục 4–5 của Anh Thư) từ
thư mục gốc của dự án:

```powershell
@'
import nbformat
from nbclient import NotebookClient

for path in [
    "notebooks/01_eda_final.ipynb",
]:
    print("Running:", path)
    nb = nbformat.read(open(path, encoding="utf-8"), as_version=4)
    NotebookClient(nb, kernel_name="python3").execute()
    nbformat.write(nb, open(path, "w", encoding="utf-8"))
    print("Done:", path)
'@ | Set-Content -Path run_notebooks.py -Encoding utf8

python run_notebooks.py
Remove-Item run_notebooks.py
```

Hai notebook thành phần `01_eda_preprocessing_nhuy.ipynb` và `02_split_metrics_anhthu.ipynb`
vẫn được giữ lại, đều chạy được độc lập từ thư mục gốc hoặc từ `notebooks/`.

## Cấu trúc

- `data/`: script tải (`download_data.py`), `data_dictionary.csv` và `raw/diabetes_raw.csv` (bỏ qua trên Git)
- `notebooks/`: `01_eda_preprocessing_nhuy.ipynb`, `02_split_metrics_anhthu.ipynb`, `01_eda_final.ipynb` (bản ghép Mốc 2) và các notebook bước tiếp theo
- `src/`: hàm tiền xử lý, đặc trưng, huấn luyện, đánh giá
- `models/`: mô hình đã huấn luyện (joblib) hoặc link tải
- `app/`: ứng dụng Streamlit
- `reports/`: báo cáo, slide, hình ảnh (`reports/figures/`)

## Tiến độ

- [x] Mốc 1 (Tuần 1): đề xuất, tải dữ liệu, từ điển dữ liệu, phân công, kho Git
- [x] Mốc 2 (Tuần 2): EDA, kế hoạch tiền xử lý, cách chia dữ liệu (Train 60% = 152.208,
  Val 20% = 50.736, Test 20% = 50.736, `random_state=42`, stratify), chỉ số (PR_AUC,
  ROC_AUC, Brier, Precision_at_Recall_0.80) — đã ghép thành `01_eda_final.ipynb`
  (từ `01_eda_preprocessing_nhuy.ipynb` và `02_split_metrics_anhthu.ipynb`)
- [x] Mốc 3 (Tuần 3): baseline + 4 mô hình (LR, Decision Tree, Random Forest, HistGradientBoosting); tốt nhất trên Validation: HistGradientBoosting, PR-AUC 0,4346. Slide: `reports/slides_m3.pptx`

Chạy lại Mốc 3: `python data/download_data.py`, sau đó chạy `notebooks/03_models_final.ipynb` (bản gộp của `03_baseline_linear_nhuy.ipynb` và `03_models_trees_anhthu.ipynb`) (lần đầu, phần mô hình cây mất hơn 20 phút)
- [ ] Mốc 4 (Tuần 4): mô hình cuối, test, phân tích lỗi, demo

### Quyết định còn mở và việc cần làm ở Mốc 3

- **Dòng trùng lặp (24.206 dòng, 9,54%):** đề xuất **giữ toàn bộ 253.680 dòng** làm bản
  chính, vì các bản sao thừa gần như toàn là lớp âm (lớp dương chỉ 1,03%) nên xóa đi sẽ làm
  tỷ lệ mắc tăng từ 13,93% lên 15,29%. Ở Mốc 3 chạy thêm một lần trên bản
  `drop_duplicates()` để so PR-AUC trên Validation; quyết định cuối cùng chốt cùng nhóm
  khi ghép notebook. Hiện notebook ghép đang chia trên đủ 253.680 dòng.
- **Rủi ro rò rỉ dữ liệu:** cùng một hồ sơ (cùng 21 đặc trưng) có thể nằm ở cả Train và
  Test do dòng trùng. Cần kiểm chứng ở Mốc 3 xem việc này có làm lệch PR-AUC và
  Precision/Recall hay không.
- **Các so sánh đã lên kế hoạch (đều đánh giá trên Validation):** BMI giữ nguyên so với
  chặn ngưỡng phân vị 1–99; `MentHlth`/`PhysHlth` giữ nguyên số ngày so với thêm đặc trưng
  nhóm 0 / 1–29 / 30; xử lý mất cân bằng bằng `class_weight="balanced"` so với chỉnh ngưỡng
  quyết định (SMOTE là tùy chọn, chỉ áp dụng trên train).

## Nhóm

| Thành viên | MSSV | Phân công |
|---|---|---|
| Huỳnh Như Ý | [MSSV] | EDA, tiền xử lý (`01_eda_preprocessing_nhuy.ipynb`), luật baseline, đánh giá theo phân nhóm, giao diện bảng hỏi |
| Phạm Thị Anh Thư | [MSSV] | Đặc trưng, chia tập & chỉ số đánh giá (`02_split_metrics_anhthu.ipynb`), huấn luyện/tinh chỉnh mô hình, phân tích ngưỡng & hiệu chỉnh xác suất, giao diện nhân viên y tế |

## Khai báo dùng AI

Nhóm dùng công cụ AI hỗ trợ học và viết mã; sẽ khai báo đầy đủ trong báo cáo.

## Lưu ý

Mô hình chỉ hỗ trợ sàng lọc, không thay thế chẩn đoán y khoa; dữ liệu tự khai,
Hoa Kỳ 2015, chưa kiểm định trên người Việt Nam.
