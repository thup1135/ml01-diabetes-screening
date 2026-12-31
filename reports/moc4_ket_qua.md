# Mốc 4: mô hình cuối, kết quả Test, phân tích lỗi

Số liệu lấy từ output đã lưu trong `notebooks/04_final_test.ipynb`.

## Mô hình cuối
HistGradientBoosting (learning_rate 0,05; 15 lá; tối đa 600 vòng; min_samples_leaf 300; L2 1,0), 21 đặc trưng gốc. Lý do: PR-AUC Validation cao nhất trong bảng results_m3.csv (0,4346; Logistic Regression 0,4242), xác suất tốt (Brier 0,097). Đánh đổi: khó giải thích hơn Logistic Regression.

Ngưỡng 0,136, chọn trên Validation để Recall ≥ 0,80.

## Kết quả Test (n = 50.736)
| Mô hình | PR-AUC | ROC-AUC | Brier | Recall | Precision |
|---|---|---|---|---|---|
| **HistGB (chọn)** | 0,4279 | 0,8275 | 0,0970 | 0,7918 | 0,3038 |
| Logistic Regression | 0,4193 | 0,8235 | 0,0980 | 0,7980 | 0,2984 |
| Luật BMI ≥ 25 và tuổi ≥ 45 | 0,1894 | 0,6453 | 0,4823 (điểm nhị phân) | 0,8222 | 0,2002 |
| Dummy | 0,1393 | 0,5000 | 0,1199 | 1,0000 | 0,1393 |

- PR-AUC đạt mốc kỳ vọng (≥ 0,41).
- Recall Test là 0,792, **thấp hơn mục tiêu 0,80 một chút**. Ngưỡng được giữ nguyên, không chỉnh theo Test.
- Precision 0,304: trung bình xét nghiệm khoảng 3,3 người để tìm 1 ca (luật thủ công: khoảng 5,0).

## Phân tích lỗi
Bỏ sót 1.472 ca. So với ca phát hiện được:

| Đặc điểm | Bỏ sót | Phát hiện |
|---|---|---|
| Huyết áp cao | 37% | 85% |
| Cholesterol cao | 39% | 73% |
| BMI trung bình | 27,7 | 33,0 |
| GenHlth (1 tốt, 5 kém) | 2,4 | 3,5 |
| Khó đi lại | 11% | 44% |
| Có vận động | 78% | 59% |

- Mô hình bỏ sót chủ yếu người "trông khỏe": ít bệnh nền, BMI thấp hơn.
- Theo giới: nữ 0,785; nam 0,799.
- Theo tuổi: dưới 40 tuổi chỉ đạt khoảng 0,30 (73/245 ca). Không dùng kết quả "thấp" để loại trừ bệnh ở người trẻ.

## Thảo luận
- **GenHlth mạnh:** nó tóm tắt tình trạng sức khỏe tổng thể. Với dữ liệu cắt ngang, không phân biệt được là nguyên nhân hay hậu quả; người đã biết mình bệnh có thể tự đánh giá thấp hơn.
- **Áp dụng cho người Việt Nam:** ngưỡng BMI cho người châu Á thấp hơn (thừa cân từ 23); tỷ lệ mắc và cách tự khai cũng có thể khác. Cần thu thập mẫu địa phương có xét nghiệm đường huyết, đo lại Recall, hiệu chỉnh và chọn lại ngưỡng.
- **Hạn chế:** dữ liệu tự khai, năm 2015, có hồ sơ trùng giữa các tập.

## Đọc riêng 20 ca âm tính giả

Trong [20 ca đã lưu](final/20_ca_am_tinh_gia.csv), 12 người không khai tăng huyết áp, 19 người không gặp khó khăn khi đi bộ và 11 người có cholesterol cao. BMI trung bình là 28,0 và điểm GenHlth trung bình là 2,15. Một dấu hiệu riêng lẻ như cholesterol cao chưa đủ để mô hình vượt ngưỡng. Mẫu nhỏ này minh họa lỗi, các tỷ lệ trong bảng phía trên tính trên toàn bộ nhóm.

## Năng lực xét nghiệm

Trên validation, nếu chỉ có 360 lượt cho 1.000 người, ngưỡng 0,14 dự kiến cần 355 lượt và bỏ sót 29 ca. Hạ xuống 0,13 cần 374 lượt và bỏ sót 27 ca. Đây là hai kịch bản lập kế hoạch, ngưỡng đánh giá chính vẫn là 0,1361175. Số liệu đã làm tròn nên cần dự phòng dao động thực tế.

Năm bảng CSV về test được khôi phục theo độ chính xác hiển thị của notebook 04. Bảng ngưỡng lấy từ gói Mốc 4. Khi tái lập, chương trình xuất thêm khoảng tin cậy và ngưỡng chính xác. Brier của luật chỉ mô tả sai số điểm 0/1, không thể hiện xác suất đã hiệu chỉnh.
