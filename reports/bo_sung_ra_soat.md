# Phụ lục đính chính ML01 — Như Ý và Anh Thư

Bổ sung sau nộp, giữ nguyên mô hình, dữ liệu gốc, ngưỡng và kết quả Test đã báo cáo. Notebook 02/04 cũ và PDF/slide/video vẫn là hồ sơ lịch sử; phụ lục này là nội dung cập nhật cho vấn đáp. Không diễn giải lại lịch sử rằng Test chưa từng được mở.

## Như Ý — Mốc 2
EDA mới chỉ sử dụng 152.208 dòng Train; [notebook](../notebooks/02_eda_train_only.ipynb) in số liệu và biểu đồ phân theo tuổi, BMI, sức khỏe chung, thu nhập và Spearman. Kiểm tra toàn bộ nguồn chỉ kiểm tra cấu trúc/hash, không dùng để quyết định đặc trưng. Giữ split seed 42. Dữ liệu UCI hiện có 253.680 dòng, 21 biến, 35.346 nhãn 1, 218.334 nhãn 0, 0 ô thiếu, 24.206 trùng dư. Bản 3 lớp cùng thứ tự cho thấy 4.631 tiền tiểu đường thuộc nhãn 0; cần xác nhận định nghĩa với GV, không tự đổi nhãn.

## Như Ý + Anh Thư — Mốc 4
Kết quả thực chạy với mô hình đã nộp trên Validation 50.736 mẫu, 7.069 nhãn 1:
- AP 0,4346173, ROC-AUC 0,8297500, Brier 0,0966690. Ngưỡng 0,1361175167518457, Recall 80,0255%, Precision 30,7179%. 5.657 TP, 12.759 FP, 1.412 FN, 30.908 TN. Cần 3,26 lượt xét nghiệm/ca.
- Ở 0,5: 1.183 TP, 870 FP, 5.886 FN, 42.797 TN. Ngưỡng thấp hơn giúp bắt được nhiều ca, đổi lại nhiều lượt xét nghiệm.
- Nữ: 2.928/3.686 ca (79,44%, 28.558 mẫu); nam: 2.729/3.383 (80,67%, 22.178 mẫu). Nhóm 18–24: 2/16 ca, 12,5%; số ca ít, không suy rộng. [Bảng tuổi](validation/recall_theo_Age.csv). [20 FN](validation/20_ca_am_tinh_gia.csv) lấy ngẫu nhiên cố định seed42 chỉ từ Validation; [so sánh toàn bộ FN/TP](validation/so_sanh_am_tinh_gia.csv).
- Kịch bản 200/1.000: trên lưới 0,01 ngưỡng 0,26 là kết quả cũ hợp lệ; xét mọi điểm phân biệt, ngưỡng 0,2532954027 cần 199,996 lượt, thấy 79,33 ca, sót 60,00 ca, Recall 56,94%. Không đạt 80%, đây chỉ là kịch bản công suất, không đổi ngưỡng gốc.
- Bản rút gọn 10 biến LR đã có, AP 0,3996 < 0,41; không thay HistGB đầy đủ. SHAP permutation trong app so với trung vị Train (hồ sơ tham chiếu tổng hợp), hiển thị ba đóng góp tuyệt đối lớn nhất theo điểm phần trăm; không khẳng định nhân quả.

## Test lịch sử và giới hạn
Test đã được mở trước bản bổ sung. Giữ nguyên PR-AUC 0,4279, Recall 0,7918, Precision 0,3038. KTC Wilson 95% từ TP=5597, FN=1472, FP=12828 đã lưu: Recall 78,21–80,11%, Precision 29,72–31,05%; giả định quan sát độc lập, hồ sơ trùng có thể làm khoảng này lạc quan. Không thể tái lập bootstrap AP Test từ số tổng hợp; cần dự đoán gốc và GV xác nhận trước khi tái lập. Không thay ngưỡng bằng Test. Kiểm định thật bằng dữ liệu ngoài có xét nghiệm đối chứng, đánh giá và hiệu chỉnh trên nhóm người Việt Nam. Cảnh báo không chẩn đoán hoặc dự báo phát bệnh mới.

## Vấn đáp
- Tại sao không sửa ngưỡng để Recall Test đạt 0,8? Vì như vậy Test trở thành Validation, mất ý nghĩa kiểm định.
- Vì sao 200 lượt không đủ? Ở ngưỡng tối ưu trong ngân sách chỉ phát hiện khoảng 57% ca; tăng năng lực xét nghiệm hoặc thay đổi mục tiêu với cán bộ y tế.
- Vì sao CI Wilson tính được mà bootstrap AP chưa? Recall/Precision chỉ cần số đếm 2×2, AP cần thứ tự điểm dự báo của từng mẫu.
- Vì sao không gọi SHAP là nguyên nhân? SHAP giải thích đầu ra mô hình so với mốc tham chiếu, không kiểm định quan hệ nhân quả.
