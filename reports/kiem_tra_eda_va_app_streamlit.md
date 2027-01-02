# Rà soát EDA và toàn bộ ứng dụng Streamlit — Huỳnh Như Ý

Phạm vi: kiểm tra sản phẩm cuối kỳ ngày 02/01/2027. Các ghi nhận lấy từ bảng và notebook đã lưu, kết quả AppTest thật trên mô hình đóng gói. Không mở Test mới.

## EDA, tiền xử lý và phân tích lỗi

- Dữ liệu 253.680 dòng, 21 biến; nhãn dương 35.346 (13,93%). Chia 152.208 Train, 50.736 Validation, 50.736 Test theo phân tầng, seed 42. Trong EDA Train-only, không dựa vào Test để quyết định xử lý.
- Dòng trùng toàn bộ đặc trưng và nhãn trên Train: 11.341 dòng sau lần xuất hiện đầu; trùng chỉ đặc trưng: 12.031 dòng. Hai định nghĩa khác nhau. Không mặc định mỗi dòng giống nhau là cùng người vì không có ID đáng tin để xác minh. Nêu hạn chế nguy cơ hồ sơ giống nhau giữa các tập; không thay split cũ.
- EDA theo tỷ lệ dương, không chỉ số ca tuyệt đối; Spearman dùng hạng phù hợp biến thứ bậc và quan hệ đơn điệu, không suy ra quan hệ nhân quả. Các nhận xét/quyết định được trình bày trong [báo cáo 25 trang](bao_cao_ml01_cap_nhat.pdf).
- FN/TP trên Validation: 1.412/5.657. BMI trung bình FN 27,76 so với TP 33,00; HighBP 36,12% so với 84,44%; GenHlth trung bình 2,44 so với 3,50. Các ca bị bỏ sót thường ít dấu hiệu rõ, tuổi mã trung bình thấp hơn; không quy kết nguyên nhân.
- Nhóm dưới 45 tuổi (Age 1–5): 213/460 ca dương phát hiện, Recall 46.30%, tổng 10,949 hồ sơ. Nữ Recall 79,44%, nam 80,67%. Cần kiểm định thêm theo nhóm, không tuyên bố công bằng chỉ dựa vào giá trị trung bình.
- Xem [20 FN](validation/20_ca_am_tinh_gia.csv), [so sánh FN/TP](validation/so_sanh_am_tinh_gia.csv), [Recall tuổi](validation/recall_theo_Age.csv) và [Recall giới](validation/recall_theo_Sex.csv).

## AppTest trang người dân

Hồ sơ giả lập: nữ, 55 tuổi, 160 cm, 78 kg, sức khỏe Tạm được, bật HighBP; các trường khác giữ mặc định. Bấm Đánh giá trên app hiện tại.

| Kết quả | Hiển thị |
|---|---|
| BMI | 30,5 |
| Xác suất mang nhãn dương | 9,7% |
| Nhóm nguy cơ theo quy ước demo | Thấp |
| SHAP CholCheck | Giảm 10,96 điểm phần trăm |
| SHAP GenHlth | Tăng 9,12 điểm phần trăm |
| SHAP HighBP | Tăng 5,12 điểm phần trăm |

Không có lỗi hay ngoại lệ trong lần chạy AppTest. SHAP so với hồ sơ tham chiếu trung vị Train; không diễn giải là hiệu ứng nhân quả. Điểm dưới ngưỡng không loại trừ bệnh. Không dùng hồ sơ này làm tư vấn y khoa.


## AppTest trang cán bộ

| Ngưỡng lưới | Xét nghiệm/1.000 | Tìm được | Bỏ sót | Lượt/ca |
|---|---:|---:|---:|---:|
| 0,14 | 355 | 110 | 29 | 3,2 |
| 0,26 | 193 | 78 | 62 | 2,5 |

Các số hiển thị làm tròn. Với ngân sách 200, lưới 0,01 chọn 0,26 (193,0 lượt, 77,7 phát hiện, 61,7 bỏ sót). Xét mọi ngưỡng phân biệt: 0,2532954; 199,996 lượt; Recall 56,94%, bỏ sót 60,00 ca/1.000. Nguồn: [bảng ngưỡng](final/bang_nguong.csv) và [ngân sách chính xác](validation/budget_200_exact.csv), đều trên Validation. Không có lỗi hay ngoại lệ trong AppTest. Kịch bản năng lực không đổi ngưỡng cá nhân.
 
## Hướng dẫn tự chạy và quay cả hai trang

Từ thư mục gốc repo, dùng Python 3.12 theo requirements.txt:

~~~sh
python -m pip install -r requirements.txt
python -m streamlit run app/app.py
~~~

Mô hình joblib và bảng ngưỡng đã có trên GitHub; không cần tải CSV, train lại hay mở Test để demo. File app/app.py hiện có giữ nguyên, không cần upload lại nếu không thay đổi. Nhập hồ sơ giả lập như trên, bấm Đánh giá, rồi đổi sang trang Cán bộ y tế và thử hai ngưỡng. Quay theo [kịch bản demo](kich_ban_demo_moc5.md); video minh họa đã có, không phải bản ghi màn hình trực tiếp.

## Tự xác nhận trước nộp

- [ ] Đọc PDF 25 trang và kiểm tra phần dữ liệu, EDA, phân nhóm.
- [ ] Mở Streamlit, tự nhập hồ sơ thử; so kết quả BMI, điểm dự đoán và SHAP.
- [ ] Tự chạy trang cán bộ, thử 0,14, 0,26 và giới hạn 200 lượt/1.000.
- [ ] Quay cả hai trang, ghép video nếu GV yêu cầu thao tác tương tác thật.
- [ ] Kiểm tra nhãn tiền tiểu đường với GV cùng Anh Thư.
- [ ] Chỉ commit những file đã đọc và xác nhận. Ghi rõ AI hỗ trợ biên soạn, kiểm thử.
