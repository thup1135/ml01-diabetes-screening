# Kịch bản quay video dự phòng — 2 phút 30 giây

Video cũ vẫn lưu trong Git. Quay lại bằng OBS hoặc công cụ quay màn hình trên máy nhóm để thể hiện đúng app sau cập nhật.

## Chuẩn bị

Huỳnh Như Ý phụ trách quay và kiểm thử toàn bộ hai trang. Anh Thư phụ trách slide và số liệu mô hình.

Từ thư mục gốc repo, cài thư viện theo README, chạy `python -m streamlit run app/app.py`. Không cần huấn luyện lại, không cần mở Test. Chọn hồ sơ minh họa giả lập, không nhập thông tin bệnh nhân thật. Quay màn hình và lời nói, không cần quay camera.

| Thời điểm | Thao tác | Lời nói gợi ý |
|---|---|---|
| 0:00–0:15 | Mở giao diện, chỉ cảnh báo | Đây là công cụ học tập phân loại nhãn Diabetes_binary trong khảo sát BRFSS 2015, không thay thế chẩn đoán. |
| 0:15–0:55 | Như Ý nhập một hồ sơ giả lập: tuổi 55, 160 cm, 78 kg, sức khỏe Tạm được, chọn huyết áp cao, các câu còn lại theo ví dụ. Bấm Đánh giá. | App tự tính BMI, mã hóa đúng các biến khảo sát và truyền qua HistGB đã huấn luyện. |
| 0:55–1:15 | Chỉ xác suất, BMI, nhóm nguy cơ và ba dòng SHAP. | AppTest hồ sơ mặc định ngoài các trường đã nêu: BMI 30,5, xác suất 9,7%, nhóm Thấp; SHAP CholCheck −10,96, GenHlth +9,12, HighBP +5,12 điểm phần trăm. Đọc lại số thật đang hiển thị. SHAP cho biết yếu tố làm điểm tăng hoặc giảm so với hồ sơ tham chiếu Train, không chứng minh nguyên nhân. |
| 1:15–1:50 | Như Ý đổi trang Cán bộ y tế; kéo ngưỡng từ 0,14 đến 0,26, chỉ số xét nghiệm và bỏ sót. | Tăng ngưỡng giúp giảm số lượt xét nghiệm, nhưng làm tăng nguy cơ bỏ sót. Bảng này tính trên Validation, không phải Test. |
| 1:50–2:15 | Nhập ngân sách 200/1.000, chỉ cả kết quả lưới và ngưỡng chính xác. | Lưới 0,01 ra 0,26. Khi xét mọi ngưỡng phân biệt, ngưỡng 0,2532954, khoảng 200 lượt, Recall 56,94%, bỏ sót khoảng 60 ca. Không thể đồng thời đạt Recall 80% và ngân sách này với mô hình hiện tại. |
| 2:15–2:30 | Kết thúc bằng cảnh báo. | Ngưỡng phục vụ minh họa và được chọn trên Validation. Chưa kiểm định tại Việt Nam; không dùng app để tự loại trừ bệnh. |

Lưu video mới dưới tên `reports/demo_m5.mp4`, cập nhật liên kết README, commit đúng thời điểm thực tế. Không thay/xóa video nộp cũ.

Video minh họa dự phòng `demo_m5_minh_hoa.mp4` đã có, không có lời thoại, dựng từ các kết quả AppTest thật; không phải bản quay màn hình app trực tiếp. Quay bản live nếu yêu cầu đề cương/GV cần thao tác thật.
