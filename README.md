# ML01 · Sàng lọc nguy cơ tiểu đường

Dự án học máy của **Huỳnh Như Ý** và **Phạm Thị Anh Thư**. Dùng 21 đặc trưng tự khai để ước lượng khả năng mang nhãn Diabetes_binary dương trong khảo sát. Công cụ học tập, không thay thế chẩn đoán y khoa. Dữ liệu Hoa Kỳ năm 2015 chưa được kiểm định tại Việt Nam.

## Bản tổng hợp để chạy và bảo vệ

- [Notebook FULL](notebooks/ML01_FULL.ipynb) · [Mở bằng Google Colab](https://colab.research.google.com/github/thup1135/ml01-diabetes-screening/blob/main/notebooks/ML01_FULL.ipynb). Hai bảng Test đã có số liệu; notebook đọc kết quả đã lưu. Không chạy lại Test để chọn mô hình.
- [Báo cáo cuối kỳ cập nhật (25 trang)](reports/bao_cao_ml01_cap_nhat.pdf) · [Slide cuối kỳ cập nhật (15 slide)](reports/slides_m5_cap_nhat.pdf) · [Checklist Mốc 5](reports/checklist_moc5.md) · [Kịch bản quay video 2 phút 30 giây](reports/kich_ban_demo_moc5.md) · [Video minh họa AppTest 2:30](reports/demo_m5_minh_hoa.mp4). Video minh họa không phải bản quay màn hình tương tác; quay bản live nếu GV yêu cầu.

## Đánh giá Test bổ sung Random Forest và Decision Tree

Ngày 02/01/2027, dùng đúng tham số đã chọn qua CV Train và ngưỡng đã lưu ở Validation. Đối chiếu kết quả Validation và file chỉ số cũ, ghi khóa trước khi mở Test. Mỗi mô hình dự đoán trên 50.736 mẫu Test một lần. Bảng 1 gốc (HistGB, LR và hai baseline) giữ nguyên; Bảng 2 bổ sung tách riêng.

| Mô hình | AP | ROC-AUC | Brier | Recall | Precision | Ngưỡng Validation | KTC AP 95% |
|---|---:|---:|---:|---:|---:|---:|---|
| RandomForest | 0,4233 | 0,8245 | 0,1749 | 0,7981 | 0,2990 | 0.4877536287 | 0,4113–0,4331 |
| DecisionTree | 0,4082 | 0,8150 | 0,1821 | 0,8034 | 0,2872 | 0.4895284436 | 0,3974–0,4193 |

HistGB vẫn là mô hình cuối, ngưỡng 0,1361175167518457, vì đã chọn dựa trên Validation. Không dùng kết quả Test bổ sung để chọn lại. Tập Test đã từng được mở, kết quả bổ sung không phải một bộ Test độc lập mới.

- [Bảng 2](reports/test_bo_sung_rf_dt/ket_qua.csv) · [Khóa Train/Validation](reports/test_bo_sung_rf_dt/khoa_train_validation.json) · [Dự đoán đã lưu](reports/test_bo_sung_rf_dt/predictions.npz) · [Mã đánh giá](src/evaluate_test_supplement.py) · [Giải thích](reports/test_bo_sung_rf_dt/README.md).
- Notebook FULL giữ RUN_MOC_4=True, RUN_FULL_SEARCH=False, RUN_TEST_BO_SUNG=True để hiển thị Bảng 2 đã chấm. Lý do: "Chấm bổ sung để so sánh theo mục C, không dùng để chọn mô hình". Cả hai bảng chỉ đọc kết quả Test. Script bổ sung có CSV thì in lại, không predict Test.

## Hồ sơ theo mốc

| Mốc | Sản phẩm |
|---|---|
| 1 · Đề xuất | [Đề xuất 2 trang tổng hợp lại](reports/de_xuat_m1.pdf) · [Từ điển](data/data_dictionary.csv) · [Kho Git](https://github.com/thup1135/ml01-diabetes-screening) |
| 2 · EDA | [EDA Train-only (bổ sung)](notebooks/02_eda_train_only.ipynb) · [EDA cũ (lịch sử)](notebooks/02_eda_final.ipynb) · [Chia tập](src/data_split.py) · [Biểu đồ](reports/figures/) |
| 3 · Thực nghiệm | [Notebook mô hình](notebooks/03_models_final.ipynb) · [Validation](reports/results_m3.csv) · [Ảnh hưởng của đặc trưng](reports/ablation_m3.csv) · [Bảng hỏi 10 biến](reports/bang_hoi_10.md) · [Slide giữa kỳ](reports/slides_m3.pptx) |
| 4 · Đánh giá và demo | [Phân tích lỗi Validation](notebooks/04_validation_audit.ipynb) · [Notebook Test lịch sử](notebooks/04_final_test.ipynb) · [Kết quả](reports/moc4_ket_qua.md) · [Ma trận nhầm lẫn](reports/final/confusion_test.png) · [Hiệu chỉnh](reports/final/calibration_test.png) · [Bảng Test](reports/final/so_sanh_test.csv) · [Ngưỡng trên 1.000 người](reports/final/bang_nguong.csv) · [Streamlit](app/app.py) · [Video minh họa 2 phút](reports/demo_m4.mp4) |
| 5 · Tổng kết | [Báo cáo cập nhật 25 trang](reports/bao_cao_ml01_cap_nhat.pdf) · [15 slide cập nhật](reports/slides_m5_cap_nhat.pdf) · [Checklist](reports/checklist_moc5.md) · [Báo cáo cũ](reports/bao_cao_ml01.pdf) · [Slide cũ](reports/slides_m5.pdf) |

Lịch sử cũ đến [ea52661](https://github.com/thup1135/ml01-diabetes-screening/commit/ea52661) được giữ nguyên. Các bản bổ sung có tên mốc trong commit. Notebook thành phần vẫn nằm trong [notebooks](notebooks/).

## Kết quả chính

HistGradientBoosting đạt PR-AUC 0,4346 trên validation. Nhóm chọn ngưỡng 0,1361 tại recall 0,8003. Trên test, PR-AUC đạt 0,4279, precision 0,3038 và **recall 0,7918, chưa đạt 0,80**. Nhóm giữ ngưỡng đã chọn. Nguồn là kết quả đã lưu trong notebook 03 và 04.

### Đối chiếu tìm kiếm 5 fold tại Mốc 3

[Bảng điểm từng fold](reports/cv_5fold_m3.csv) ghi 68 cấu hình và 340 điểm average precision. Dùng 152.208 dòng train, StratifiedKFold có xáo trộn, seed 42, scikit-learn 1.10.0 và thư mục đệm trống. Mỗi cấu hình thắng được huấn luyện lại trên toàn bộ train trước khi chấm validation. Thứ hạng tính riêng từng họ mô hình theo trung bình chưa làm tròn. Độ lệch chuẩn dùng mẫu số 5.

| Mô hình | Cấu hình thử | AP trung bình CV | Độ lệch chuẩn | AP validation |
|---|---:|---:|---:|---:|
| Logistic Regression (LR) | 20 | 0,425281 | 0,008095 | 0,424233 |
| Decision Tree | 20 | 0,410050 | 0,007732 | 0,411943 |
| Random Forest | 8 | 0,429326 | 0,008618 | 0,430104 |
| HistGradientBoosting | 20 | 0,434070 | 0,007764 | 0,434617 |

Cả bốn cấu hình thắng và các chỉ số validation khớp [bảng Mốc 3 trước khi rà soát](https://github.com/thup1135/ml01-diabetes-screening/blob/c03089f/reports/results_m3.csv). Xem bảng đối chiếu ở [slide giữa kỳ số 3](reports/slides_m3.pptx), [trang 9 báo cáo](reports/bao_cao_ml01.pdf#page=9) và [slide cuối kỳ số 9](reports/slides_m5.pdf#page=9).

**Hồi quy logistic** đạt AP CV cao nhất trong 20 cấu hình hồi quy với L1, C ≈ 2,46583 và trọng số lớp mặc định. AP validation của cấu hình này là 0,424233, chỉ cao hơn 0,000009 so với L2 mặc định (0,424224). Nhóm giữ L2 với C = 1 làm đối chứng trên Test. HistGB vẫn là mô hình chính.

 Trong lần chạy lại, cấu hình L2 cân bằng với C ≈ 62,20026 đứng thứ 8, C ≈ 0,46894 đứng thứ 9. Cả hai cùng hiển thị 0,42370 khi làm tròn. Bản cũ chỉ lưu một phần bảng CV nên không thể so sánh từng fold cũ. Các cột thời gian trong CSV validation giữ giá trị lần chạy gốc. Không dùng Test trong lần đối chiếu này.

## Cài đặt và demo

Chạy từ thư mục gốc với Python 3.12. Xem [các phiên bản thư viện](requirements.txt).

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app/app.py
```

Trên Windows PowerShell, thay dòng kích hoạt bằng `.\.venv\Scripts\Activate.ps1`. Kho đã có [mô hình HistGB](models/final_model.joblib) huấn luyện trên 152.208 dòng BRFSS 2015 với scikit-learn 1.10.0. Có thể chạy ngay cả hai trang mà không cần CSV. Trang người dân hiển thị xác suất, nhóm nguy cơ và 3 yếu tố SHAP (permutation, tham chiếu trung vị Train). Nếu thiếu tệp mô hình, ứng dụng chỉ minh họa luật BMI và tuổi. Trang cán bộ đọc bảng validation đã lưu. Nhập giới hạn 200 lượt trên 1.000 người: ngưỡng lưới 0,26, ngưỡng chính xác 0,2532954; khoảng 200 lượt, Recall 56,94%, bỏ sót khoảng 60 ca/1.000. Mục lập kế hoạch độc lập với thanh trượt và ngưỡng dùng cho cá nhân.

Bản huấn luyện lại dừng ở vòng 210. PR-AUC, recall và precision trên 50.736 dòng validation khớp [kết quả Mốc 3](reports/results_m3.csv) tại ngưỡng 0,1361175167518457. Các số liệu test vẫn lấy từ lần đánh giá ban đầu.

## Tùy chọn • Tải dữ liệu và huấn luyện lại

Nguồn [CDC BRFSS 2015, UCI 891](https://doi.org/10.24432/C53919). UCI dẫn chiếu điều kiện sử dụng của nguồn liên kết. [Bản Kaggle dự phòng](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset) ghi CC0. Chọn bộ 253.680 dòng, 21 biến, 13,93% dương tính. Không dùng bản cân bằng.

1. Chạy `python data/download_data.py`. Nếu đã có ZIP, thay bằng `python -m src.import_zip "duong-dan/diabetes_raw.zip"`. ZIP cần chứa `diabetes_raw.csv` hoặc `diabetes_binary_health_indicators_BRFSS2015.csv`. Lệnh nhập từ chối ghi đè. CSV nằm tại `data/raw/diabetes_raw.csv` và không đưa lên Git.
2. Chạy `python -m src.final_eval --model-only` để huấn luyện trên train và chọn ngưỡng trên validation. Lệnh tạo mô hình cục bộ, giữ nguyên báo cáo test.
3. Khởi động lại Streamlit với cùng môi trường Python. Chỉ nạp tệp joblib từ nguồn tin cậy.

## Tái lập và kiểm thử

- Chạy `python -m unittest discover -s tests -v` để kiểm tra mô hình đi kèm, giao diện, cấu hình tìm kiếm và huấn luyện thử trong thư mục tạm. Nếu có CSV gốc, bộ kiểm thử đối chiếu thêm các chỉ số validation và cả 59 dòng của bảng ngưỡng.
- Dùng `jupyter lab` rồi chạy notebook 02_eda_train_only và 03_models_final theo thứ tự. Notebook 02_eda_final cũ giữ làm lịch sử. Mốc 3 thực hiện tìm kiếm 5 fold trên train, có thể tốn nhiều thời gian. Xem [không gian tìm kiếm cây](src/train_trees.py). Notebook 03 dùng RandomizedSearchCV cho hồi quy và ParameterSampler với StratifiedKFold cho cây. Để tái lập đúng kết quả hồi quy, mã giữ bộ giải liblinear của lần chạy gốc và lấy mẫu C trước khi quy đổi sang alpha = 1/C. scikit-learn 1.10.0 có cảnh báo liblinear sẽ bị loại bỏ ở bản sau.
- Notebook 04_validation_audit đọc bảng validation mới; tái tạo bằng `python -m src.validation_audit`. Notebook 04_final_test đọc kết quả lịch sử, không chạy Test mới. Lệnh `python -m src.final_eval` mặc định model-only; chỉ tái lập Test lịch sử khi giảng viên xác nhận, bằng cờ `--evaluate-test --protocol-note`, lưu riêng trong reports/test_recheck. Không chọn lại theo Test.

- Đối chiếu API RandomizedSearchCV cho cây (tùy chọn, chỉ Train): `python -m src.reproduce_randomized_search --model DecisionTree` (hoặc `RandomForest`, `HistGradientBoosting`). Mã đã kiểm thử nhỏ trên dữ liệu giả lập, chưa chạy toàn bộ; không ghi đè kết quả hoặc mô hình đã nộp.
- Kiểm thử ngày 02/01/2027: 10/10 unit test thành công với CSV gốc, Python 3.12 và scikit-learn 1.10.0; không chấm Test mới.

## Phân công và sử dụng AI

- Bàn giao cuối kỳ: [Rà soát EDA và toàn bộ app — Như Ý](reports/kiem_tra_eda_va_app_streamlit.md) · [Rà soát mô hình và slide — Anh Thư](reports/kiem_tra_mo_hinh_va_slide.md). Báo cáo 25 trang và slide 15 trang dùng chung khi bảo vệ.

- **Huỳnh Như Ý** phụ trách hoàn thiện báo cáo, EDA, tiền xử lý, luật tham chiếu, đánh giá phân nhóm, toàn bộ app Streamlit (người dân và cán bộ), kiểm thử ứng dụng và video demo.
- **Phạm Thị Anh Thư** phụ trách chia tập, đặc trưng, huấn luyện, tinh chỉnh, phân tích ngưỡng, rà soát hai bảng Test, slide cuối kỳ và README.
- Đây là phân công hoàn tất Mốc 5; lịch sử và trách nhiệm ở các mốc cũ giữ nguyên.
- AI hỗ trợ viết và rà mã, kiểm thử, khôi phục bảng từ đầu ra notebook, biên soạn báo cáo, slide và video. Các chỉ số thực nghiệm lấy từ hồ sơ của nhóm và lần chạy Test bổ sung đã lưu.

## Bổ sung rà soát sau nộp

- Hash SHA-256 theo giá trị nguyên và thứ tự dòng: `dc49331d01d513539eb4a1a60be271f685f5324aa6f057fe7ebc2f421ac82476`. Kiểm tra cả cache hiện có, ZIP dự phòng và dữ liệu tự tải. Nếu file sai, `python data/download_data.py --force` sẽ chỉ thay sau khi xác minh thành công. Cache CV được khóa theo dữ liệu Train, tham số và phiên bản thư viện.
- Đối chiếu bản binary với bản 3 lớp cùng thứ tự: 4.631 dòng tiền tiểu đường nằm ở nhãn binary 0; 35.346 dòng tiểu đường nằm ở nhãn 1; cần giảng viên xác nhận sự khác biệt với mô tả đề cương. Không đổi nhãn hay train để phù hợp cách diễn đạt.
- EDA cũ mô tả toàn dữ liệu (có cả Test) và Test đã được mở trong bản nộp. Bản EDA mới chỉ dùng Train để giảm rò rỉ trong quy trình tương lai, không xóa việc Test lịch sử đã lộ. Không khẳng định Test cũ độc lập hoàn toàn.
- Phân tích lỗi mới: [bảng validation](reports/validation/metrics_validation.csv), [Recall theo giới](reports/validation/recall_theo_Sex.csv), [theo tuổi](reports/validation/recall_theo_Age.csv), [20 FN](reports/validation/20_ca_am_tinh_gia.csv), [FN/TP](reports/validation/so_sanh_am_tinh_gia.csv), [ngân sách chính xác](reports/validation/budget_200_exact.csv). Tất cả dùng mô hình khóa và ngưỡng 0,1361175167518457. Phần phân tích lỗi và ngưỡng không dùng Test; bảng RF/DT bổ sung được lưu riêng.
- KTC 95% Wilson của Recall và Precision trên Test lịch sử được tính từ số đếm đã lưu: [bảng CI](reports/test_ci_from_saved_counts.csv). AP bootstrap Test không thể khôi phục từ bảng làm tròn; cần dự đoán gốc/quy trình được GV duyệt. Không bịa CI AP.
- PDF, slide, video trước đó được giữ làm hồ sơ lịch sử. Dùng [phụ lục đính chính](reports/bo_sung_ra_soat.md) khi trình bày. Các số test cũ không thay đổi; không dùng Test để quyết định cải thiện.
