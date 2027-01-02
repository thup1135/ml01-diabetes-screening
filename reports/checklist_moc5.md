# Checklist nộp cuối kỳ ML01 — đối chiếu đề cương

Cập nhật 02/01/2027. Các sản phẩm trước đó giữ nguyên lịch sử; không sửa ngày commit, không lựa chọn lại ngưỡng từ Test.

## Tám sản phẩm phải nộp (Phần 4 và ML01/F)

| STT | Sản phẩm | Tình trạng / nơi lấy |
|---|---|---|
| 1 | Báo cáo PDF 15–25 trang | [Bản cập nhật 25 trang](bao_cao_ml01_cap_nhat.pdf), đồng bộ dữ liệu, EDA, mô hình, phân tích lỗi và AI |
| 2 | Source code | [Kho Git](https://github.com/thup1135/ml01-diabetes-screening); mỗi thành viên cần tự xác nhận lịch sử đóng góp |
| 3 | Dataset/phiên bản/giấy phép | [Script tải](../data/download_data.py), [từ điển](../data/data_dictionary.csv), DOI và hash trong README |
| 4 | Notebook đã chạy | [FULL](../notebooks/ML01_FULL.ipynb), [EDA Train](../notebooks/02_eda_train_only.ipynb), [Mô hình](../notebooks/03_models_final.ipynb), [Validation](../notebooks/04_validation_audit.ipynb); Test lịch sử giữ nguyên |
| 5 | Mô hình | [HistGB joblib](../models/final_model.joblib), ngưỡng đã khóa từ Validation |
| 6 | Demo và video dự phòng | [Streamlit](../app/app.py), [video 2 phút bản cũ](demo_m4.mp4). [Video minh họa 2:30 từ AppTest](demo_m5_minh_hoa.mp4); cần quay bản tương tác thật nếu GV yêu cầu |
| 7 | Slide 10–15 trang | [15 slide cập nhật](slides_m5_cap_nhat.pdf), dùng cho 12 phút trình bày |
| 8 | README | [Hướng dẫn cài, dữ liệu, kiểm thử và tái lập](../README.md) |

## Các bước của mục E

- EDA: 21 biến, tỷ lệ theo Age/BMI/GenHlth/Income, trùng, Spearman và quyết định; bản cập nhật chỉ làm EDA trên Train, không coi việc này xóa được lần Test cũ đã lộ.
- Tiền xử lý: chia 60/20/20, seed 42, giữ biến thứ bậc, so sánh winsorize, Pipeline và class_weight/ngưỡng.
- Đặc trưng: 4 đặc trưng mới, chọn biến MI/L1, ablation và bảng hỏi 8–10 so với 21.
- Mô hình: 2 baseline, LR, DT, RF, HistGB trên Validation; 5 fold, 68 cấu hình, 340 điểm; kết quả gốc dùng RandomizedSearchCV với LR và ParameterSampler + StratifiedKFold có cache cho cây. Có mã RandomizedSearchCV đúng API cho cây để đối chiếu riêng, chưa chạy toàn bộ dữ liệu.
- Đánh giá: PR-AUC chính, precision/recall, ROC-AUC, Brier, calibration, ma trận nhầm lẫn; ngưỡng lấy từ Validation.
- Ứng dụng: 21 biến, BMI tự tính, SHAP, nhóm nguy cơ, trang cán bộ và ngân sách 200/1.000 trên Validation.
- Phân tích: nhóm giới/tuổi, 20 FN, toàn bộ FN so TP trên Validation, GenHlth, giới hạn và hướng kiểm định Việt Nam.

## Ba điểm phải trình bày trung thực

1. **Mục C — đã có đủ bốn mô hình ML trên cùng Test:** Bảng 1 giữ HistGB, LR và hai baseline. Bảng 2 RF và DT bổ sung ngày 02/01/2027, tham số và ngưỡng khóa từ Train/Validation; RF AP 0,4233, DT AP 0,4082. Không lựa chọn lại mô hình bằng Test. Đây là lần đánh giá sau trên tập Test đã mở, không phải kiểm định độc lập mới. [Hồ sơ kết quả](test_bo_sung_rf_dt/README.md).
2. **Định nghĩa lớp dương:** đối chiếu dữ liệu cùng thứ tự, 4.631 tiền tiểu đường thuộc binary 0, 35.346 tiểu đường thuộc binary 1. Khác mô tả đề cương; xin GV xác nhận phiên bản/ánh xạ, không tự đổi nhãn hay giả định kết quả mới.
3. **Mốc kỳ vọng:** AP Test lịch sử HistGB 0,4279 đạt 0,41; Recall Test 0,7918 chưa đạt 0,80. Validation 0,8003 đạt mục tiêu chọn ngưỡng. CI Wilson từ số đếm gốc; CI AP Test chưa có nếu không có dự đoán gốc.

## Kiểm thử ngày cập nhật

Python 3.12; scikit-learn 1.10.0; SHAP 0.49.1. Chạy `python -m unittest discover -s tests -v`: 10/10 thành công (12,216 giây) trên bản sao có CSV gốc. Kiểm tra fingerprint, mô hình, SHAP, cả hai trang, 59 hàng ngưỡng và cơ chế chặn Test. Bộ kiểm thử này không chấm Test; lần bổ sung RF/DT được thực hiện riêng sau khi khóa Validation. Mã RandomizedSearchCV cây kiểm thử nhỏ trên dữ liệu giả lập, không phải kết quả chính thức.


## Phần việc cuối cùng của nhóm

- Như Ý: báo cáo, EDA, phân tích âm tính giả; chạy và kiểm thử cả trang người dân lẫn trang cán bộ, quay toàn bộ video tương tác nếu cần.
- Anh Thư: xác nhận cấu hình CV, mô hình, ngưỡng, hai bảng Test, hoàn thiện slide và README.
- Cả hai: hỏi GV về nhãn, xác nhận cách trình bày Test bổ sung, xác nhận PDF/slide mở được trên máy cá nhân và nộp link Git; tập bảo vệ, hiểu cả phần của bạn. Không backdate commit.

## Phân công bàn giao cuối kỳ (điều chỉnh)

Phân công mới áp dụng cho trách nhiệm hoàn tất và bảo vệ Mốc 5, không thay đổi lịch sử đóng góp tại các mốc trước.

- **Như Ý:** báo cáo PDF 25 trang, checklist, rà soát EDA/tiền xử lý/FN, cả hai trang app, video và kịch bản quay. File: `reports/bao_cao_ml01_cap_nhat.pdf`, `reports/checklist_moc5.md`, `reports/kiem_tra_eda_va_app_streamlit.md`, `reports/demo_m5_minh_hoa.mp4`, `reports/kich_ban_demo_moc5.md`.
- **Anh Thư:** 15 slide, rà soát mô hình/ngưỡng, notebook FULL, mã và hồ sơ Test bổ sung, README. File: `reports/slides_m5_cap_nhat.pdf`, `reports/kiem_tra_mo_hinh_va_slide.md`, `notebooks/ML01_FULL.ipynb`, `src/evaluate_test_supplement.py`, `reports/test_bo_sung_rf_dt/`, `README.md`.
- Hai bộ không trùng file. Ý đưa phần đã xác nhận lên trước; Thư đưa phần đã xác nhận lên sau và cập nhật README cuối cùng. Không viết lại lịch sử, không đổi ngày commit. Phân công là trách nhiệm rà soát/bảo vệ, không khẳng định người nào tự viết nội dung AI hỗ trợ.
