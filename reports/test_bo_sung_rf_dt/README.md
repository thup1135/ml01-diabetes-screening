# Đánh giá Test bổ sung – Random Forest và Decision Tree
Ngày 02/01/2027. Đây là lần đánh giá bổ sung trên Test đã từng mở, không phải Test độc lập mới. Hai mô hình được huấn luyện trên Train với CV thắng đã ghi ở results_m3.csv, đối chiếu AP/ROC-AUC/Brier và ngưỡng trên Validation. Ghi file khóa trước khi dự đoán Test một lần mỗi mô hình. Không thay đổi HistGB hay kết quả Test gốc.

| Mô hình | AP | ROC-AUC | Brier | Recall | Precision | Ngưỡng Validation | KTC AP 95% |
|---|---:|---:|---:|---:|---:|---:|---|
| RandomForest | 0,4233 | 0,8245 | 0,1749 | 0,7981 | 0,2990 | 0.4877536287 | 0,4113–0,4331 |
| DecisionTree | 0,4082 | 0,8150 | 0,1821 | 0,8034 | 0,2872 | 0.4895284436 | 0,3974–0,4193 |

- RF: 200 cây, max_depth=16, min_samples_leaf=50, max_features=0,3, class_weight=balanced, seed 42. DT: max_depth=12, min_samples_leaf=200, criterion=gini, class_weight=balanced, seed 42. 21 cột gốc. Cả hai ngưỡng giữ đúng giá trị đã lưu.
- Kết quả RF Validation được tái lập với AP khớp đến 10 chữ số thập phân. Sai số dấu phẩy động rất nhỏ khi cộng xác suất từ cây có thể khiến đúng một hồ sơ ở ngưỡng rơi sang phía khác; file khóa ghi Recall thực đo tại ngưỡng gốc 80,025% (bảng Validation cũ 80,040%). Không sửa ngưỡng sau khi thấy Test.
- Brier của DT/RF lớn hơn HistGB do xác suất chưa hiệu chỉnh và trọng số lớp cân bằng; Brier thấp hơn tốt hơn.
- KTC AP 95% bootstrap 200 lần từ các dự đoán Test đã lưu; không dự đoán lại Test khi tính CI. Giả định mẫu độc lập có thể lạc quan nếu hồ sơ trùng.
- File khoa_train_validation.json ghi cấu hình, ngưỡng, hash dữ liệu và hash ba tệp gốc, thời điểm khóa trước khi chấm. bat_dau_test.json là dấu đã bắt đầu. predictions.npz lưu điểm, nhãn và chỉ số Test theo đúng thứ tự; ket_qua.csv là kết quả thực nghiệm. Chạy lại script khi đã có CSV chỉ đọc kết quả.
- Bảng 1 gốc: [so_sanh_test.csv](../final/so_sanh_test.csv), giữ nguyên byte. Mô hình HistGB được chọn từ Validation với ngưỡng 0,1361175167518457. Không chọn lại dù DT đạt Recall 80%.
- Mã: [src/evaluate_test_supplement.py](../../src/evaluate_test_supplement.py). Notebook FULL Bảng 2 đọc CSV đã lưu, không tự mở Test nữa. Cùng tập 50.736, tổng cộng bốn mô hình ML và hai baseline liên quan.
