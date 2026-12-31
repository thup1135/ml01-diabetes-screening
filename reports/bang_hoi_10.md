# Mốc 3 · Bảng hỏi rút gọn

Theo mục 6 của [notebook thực nghiệm](../notebooks/03_models_final.ipynb), 10 biến có thông tin tương hỗ cao nhất đều được L1 giữ lại. Mỗi dòng ứng với một biến của mô hình. Miền mã hóa theo [từ điển](../data/data_dictionary.csv).

1. Bạn tự đánh giá sức khỏe chung thế nào, từ rất tốt đến kém? (GenHlth)
2. Bạn từng được thông báo bị tăng huyết áp chưa? (HighBP)
3. Chiều cao và cân nặng hiện tại là bao nhiêu? (BMI bằng kg chia cho bình phương chiều cao theo mét)
4. Bạn từng được thông báo cholesterol cao chưa? (HighChol)
5. Bạn bao nhiêu tuổi? (Age)
6. Bạn có gặp khó khăn lớn khi đi bộ hoặc leo cầu thang không? (DiffWalk)
7. Trong 30 ngày qua có bao nhiêu ngày sức khỏe thể chất không tốt? (PhysHlth)
8. Thu nhập hộ gia đình hằng năm thuộc nhóm nào theo bảng BRFSS, tính bằng USD? (Income)
9. Bạn từng mắc bệnh mạch vành hoặc nhồi máu cơ tim chưa? (HeartDiseaseorAttack)
10. Bậc học cao nhất bạn đã hoàn thành là gì? (Education)

| Số biến | PR-AUC validation | ROC-AUC | Precision khi Recall ≥ 0,80 |
|---:|---:|---:|---:|
| 8 | 0,3978 | 0,8161 | 0,2900 |
| 10 | 0,3996 | 0,8171 | 0,2907 |
| 21 | 0,4067 | 0,8221 | 0,2984 |

Giảm từ 21 xuống 10 biến làm PR-AUC giảm 0,0071 trong cùng thí nghiệm. Bản này phục vụ so sánh thời lượng phỏng vấn. Demo HistGB vẫn cần đủ 21 biến.
