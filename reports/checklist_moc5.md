# Checklist nộp cuối kỳ ML01 — đối chiếu đề cương

Cập nhật 02/01/2027. Các sản phẩm trước đó giữ nguyên lịch sử; không sửa ngày commit, không lựa chọn lại ngưỡng từ Test.

## Tám sản phẩm phải nộp (Phần 4 và ML01/F)

| STT | Sản phẩm | Tình trạng / nơi lấy |
|---|---|---|
| 1 | Báo cáo PDF 15–25 trang | [Bản cập nhật 20 trang](bao_cao_ml01_cap_nhat.pdf), đồng bộ dữ liệu, EDA, mô hình, phân tích lỗi và AI |
| 2 | Source code | [Kho Git](https://github.com/thup1135/ml01-diabetes-screening); mỗi thành viên cần tự xác nhận lịch sử đóng góp |
| 3 | Dataset/phiên bản/giấy phép | [Script tải](../data/download_data.py), [từ điển](../data/data_dictionary.csv), DOI và hash trong README |
| 4 | Notebook đã chạy | [FULL](../notebooks/ML01_FULL.ipynb), [EDA Train](../notebooks/02_eda_train_only.ipynb), [Mô hình](../notebooks/03_models_final.ipynb), [Validation](../notebooks/04_validation_audit.ipynb); Test lịch sử giữ nguyên |
| 5 | Mô hình | [HistGB joblib](../models/final_model.joblib), ngưỡng đã khóa từ Validation |
| 6 | Demo và video dự phòng | [Streamlit](../app/app.py), [video 2 phút bản cũ](demo_m4.mp4). AppTest thành công; **cần quay lại video theo app mới** |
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

1. **Mục C chưa đáp ứng hoàn toàn:** Test gốc chỉ có HistGB, LR và hai baseline. RF là bảng bổ sung riêng, chưa có số liệu và chưa chạy Test mới. Giữ RUN_TEST_BO_SUNG=False khi chưa được GV xác nhận; nếu được phép, chấm RF đã chọn từ Train/Validation một lần, ghi protocol và lưu riêng. Không chọn lại mô hình theo Test.
2. **Định nghĩa lớp dương:** đối chiếu dữ liệu cùng thứ tự, 4.631 tiền tiểu đường thuộc binary 0, 35.346 tiểu đường thuộc binary 1. Khác mô tả đề cương; xin GV xác nhận phiên bản/ánh xạ, không tự đổi nhãn hay giả định kết quả mới.
3. **Mốc kỳ vọng:** AP Test lịch sử HistGB 0,4279 đạt 0,41; Recall Test 0,7918 chưa đạt 0,80. Validation 0,8003 đạt mục tiêu chọn ngưỡng. CI Wilson từ số đếm gốc; CI AP Test chưa có nếu không có dự đoán gốc.

## Kiểm thử ngày cập nhật

Python 3.12; scikit-learn 1.10.0; SHAP 0.49.1. Chạy `python -m unittest discover -s tests -v`: 10/10 thành công (12,216 giây) trên bản sao có CSV gốc. Kiểm tra fingerprint, mô hình, SHAP, cả hai trang, 59 hàng ngưỡng và cơ chế chặn Test. Không chạy đánh giá Test mới. Mã RandomizedSearchCV cây kiểm thử nhỏ trên dữ liệu giả lập, không phải kết quả chính thức.

## Phần việc cuối cùng của nhóm

- Như Ý: kiểm tra trình bày EDA và âm tính giả; chạy app người dân, quay đoạn nhập bảng hỏi, BMI, nguy cơ, SHAP; tự commit phần đóng góp thật.
- Anh Thư: xác nhận cấu hình CV, ngưỡng, hai bảng Test; chạy app cán bộ, quay thanh trượt/ngân sách chính xác; tự commit phần đóng góp thật.
- Cả hai: hỏi GV về nhãn và Test RF, quay video dự phòng mới 2–3 phút, xác nhận PDF/slide mở được trên máy cá nhân và nộp link Git; tập bài bảo vệ 12 phút (khoảng 6 phút/người), hiểu cả phần của bạn. Không backdate commit.
