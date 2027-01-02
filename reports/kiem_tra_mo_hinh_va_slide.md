# Rà soát mô hình, đánh giá và slide — Phạm Thị Anh Thư

Phạm vi: đối chiếu kết quả notebook và CSV đã lưu; gồm kết quả Test bổ sung đã chạy và hai bảng riêng.

## Kết quả và quy trình thực nghiệm

- Chia tầng 60/20/20, seed 42. Dò tham số 5 fold trên Train, báo trung bình và độ lệch chuẩn; Validation chọn mô hình và ngưỡng. AP là cách tính PR-AUC dạng average precision dùng trong bài.
- Validation AP: Dummy 0,1393; luật BMI/tuổi 0,1913; Logistic Regression 0,4242; Decision Tree 0,4119; Random Forest 0,4301; HistGB 0,4346. HGB chọn ngưỡng 0,1361175167518457, Recall 0,8003, Precision 0,3072. Không dùng Accuracy để chọn.
- LR dùng RandomizedSearchCV; cây trong lần gốc dùng ParameterSampler + StratifiedKFold có cache. Mã RandomizedSearchCV API cho cây đã kiểm thử trên dữ liệu giả lập, chưa chạy toàn bộ. Không mô tả sai là đã dùng API này cho kết quả cũ.
- Bảng Test gốc tách biệt: HistGB, LR, luật và Dummy. HGB AP 0,4279; Recall 0,7918; Precision 0,3038. Recall Test chưa đạt 0,80. KTC Wilson từ số đếm gốc; chưa có CI AP gốc.
- RF và DT đã bổ sung Test ngày 02/01/2027 trên đúng 50.736 mẫu. RF AP 0,4233, Recall 79,81%, Precision 29,90%; DT AP 0,4082, Recall 80,34%, Precision 28,72%. Khóa tham số và ngưỡng từ Train/Validation trước khi chấm. Giữ HistGB. [Hồ sơ kết quả](test_bo_sung_rf_dt/README.md).
- Kiểm thử 10/10 unit test thành công với CSV gốc trong môi trường Python 3.12, sklearn 1.10.0, SHAP 0.49.1; không chấm Test mới.


## Rà soát ngưỡng cho phần thuyết trình

Các ngưỡng lấy từ Validation, không chọn lại trên Test. Ngưỡng chốt 0,1361175167518457. Khi năng lực giới hạn 200/1.000, ngưỡng lưới 0,26; ngưỡng chính xác 0,2532954; Recall 56,94%. Các số liệu này phục vụ giải thích mô hình và quyết định, còn Như Ý chịu trách nhiệm kiểm tra và demo cả hai trang Streamlit. Xem [rà soát ứng dụng](kiem_tra_eda_va_app_streamlit.md).

## Tự xác nhận trước nộp

- [ ] Đọc PDF 15 slide và kiểm tra số liệu mô hình, ngưỡng, hai bảng Test.
- [ ] Đối chiếu slide với FULL, PDF báo cáo 25 trang và CSV thực nghiệm.
- [ ] Nắm nguyên lý LR, DT, RF, HistGB, CV và cách chọn ngưỡng.
- [ ] Cùng Ý xác nhận cách ánh xạ nhãn với GV, giải thích rõ lần đánh giá bổ sung.
- [ ] Cập nhật README sau khi Như Ý đưa phần của mình lên.
- [ ] Commit các sản phẩm đã xác nhận; ghi rõ AI hỗ trợ biên soạn, kiểm thử.
