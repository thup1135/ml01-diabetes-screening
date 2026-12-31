# Mốc 4: mô hình cuối, kết quả Test, phân tích lỗi

Số liệu dưới đây lấy từ output lịch sử của `notebooks/04_final_test.ipynb`. Phân tích nhóm và 20 FN cũ dùng Test, không đáp ứng yêu cầu Validation; bản bổ sung đúng tập nằm ở [phụ lục](bo_sung_ra_soat.md) và [notebook Validation](../notebooks/04_validation_audit.ipynb). Không được dùng lỗi Test để điều chỉnh ngưỡng. [KTC Wilson từ số đếm cũ](test_ci_from_saved_counts.csv), không đánh giá lại Test.

## Mô hình cuối
HistGradientBoosting (learning_rate 0,05; 15 lá; tối đa 600 vòng; min_samples_leaf 300; L2 1,0), 21 đặc trưng gốc. Lý do: PR-AUC Validation cao nhất trong bảng results_m3.csv (0,4346; Logistic Regression 0,4242), Brier validation 0,0967. Đánh đổi: khó giải thích hơn Logistic Regression.

Ngưỡng 0,136, chọn trên Validation để Recall ≥ 0,80.

## Kết quả Test (n = 50.736)

[Bảng 5-fold](cv_5fold_m3.csv) ghi AP CV trung bình của HistGB là 0,434070 và độ lệch chuẩn 0,007764. Hồi quy L1 thắng tìm kiếm trong nhóm hồi quy với C ≈ 2,46583. Vì AP validation của L1 (0,424233) gần bằng L2 (0,424224), nhóm dùng L2 mặc định với C = 1 làm đối chứng trong bảng Test dưới đây.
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

### Tình huống vấn đáp với 200 lượt trên 1.000 người

Trên lưới validation cách nhau 0,01, lọc các dòng có `xet_nghiem <= 200` trước khi làm tròn rồi lấy ngưỡng nhỏ nhất. Ngưỡng 0,25 cần 203,45 lượt nên vượt giới hạn. **Ngưỡng 0,26** cần 192,98 lượt, phát hiện 77,66 và bỏ sót 61,67 ca trên 1.000 người. Recall dự kiến khoảng 55,7%. Nếu bắt buộc duy trì recall 80%, ngân sách này chưa đủ. Ở ngưỡng gốc 0,1361175, ước tính cần 363 lượt và bỏ sót 28 ca. Khi áp dụng thực tế phải kiểm tra lại phân bố nguy cơ và số lượt mời tại địa phương.

## Đối chiếu mô hình đã khóa

Hai hình dưới đây được tái lập từ mô hình đã lưu và chỉ số chia tập Mốc 2, giữ nguyên cấu hình và ngưỡng đã chọn trên validation.

![Ma trận nhầm lẫn ở hai ngưỡng](final/confusion_test.png)

Hạ ngưỡng từ 0,5 xuống 0,1361 giúp phát hiện thêm 4.487 ca trong 50.736 người. Số dương tính giả tăng thêm 11.978. Dùng ngưỡng đã chọn để so sánh với luật tay và các mô hình khác trên cùng tập test.

![Đường hiệu chỉnh xác suất](final/calibration_test.png)

Mười nhóm phân vị nằm gần đường chéo, với Brier 0,0970. Cần kiểm tra thêm theo tuổi vì mức hiệu chỉnh chung có thể che khuất khác biệt giữa các nhóm.
