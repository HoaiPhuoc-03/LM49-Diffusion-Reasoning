# 02 – Tổng hợp nghiên cứu cho LM49

Với cùng mô hình và cùng dữ liệu, cách tính điểm cho từng token ảnh hưởng thế nào đến độ chính xác và chi phí hậu huấn luyện? Nhóm chọn hai cách tính điểm để trả lời câu hỏi này trên GSM8K.

| Phương pháp | Cách tính điểm | Vai trò trong LM49 |
| --- | --- | --- |
| Sampled-position PKL | Lấy mẫu vị trí trong lời giải. Mỗi bản sao đầu vào che riêng một token để dự đoán nó từ phần còn lại. | Phương pháp chính. Số vị trí lấy mẫu quyết định số ngữ cảnh cần xử lý. |
| Adapted diffu-GRPO | Che toàn bộ phần nội dung lời giải, đọc xác suất tại các vị trí hợp lệ sau một lượt dự đoán. | Đối chứng có huấn luyện, dùng cùng checkpoint, dữ liệu, reward và thiết lập sinh với sampled PKL. |
| PKL-U | Che đồng thời nhiều token trong cùng một ngữ cảnh. | Phương án dự phòng nếu phép đo cho thấy có lợi về bộ nhớ hoặc thời gian. |

**Căn cứ chọn phương pháp.** Phong kiểm tra cách ghép nhiều vị trí che trong một lượt trên Transformer nhỏ. Kết quả gần khớp với cách che riêng từng token ở mô hình một tầng và lệch ở mô hình hai tầng. Nhóm chọn cách che riêng để kiểm tra được ngữ cảnh của từng dự đoán. [Phân tích PADRE](02A_PADRE_REVIEW.md) · [PoC trên CPU](../../poc/PADRE_POC_EVIDENCE.md)

**Căn cứ chọn đối chứng.** Kiệt khảo sát d1, VRPO, wd1 và AGRPO. Với d1, nhóm có thể dùng lại vòng sinh lời giải và thay thành phần tính điểm. E4 của Thi đã ghi nhận bước cập nhật LoRA bằng diffu-GRPO trên T4. Cấu hình đối chứng GĐ2 sẽ dùng bộ chấm chung và khởi tạo từ LLaDA-8B-Instruct. [Khảo sát phương pháp](02B_RELATED_WORK.md) · [Báo cáo khả thi](05_FEASIBILITY_REPORT.md)

**Cách đo.** So sánh với checkpoint ban đầu để đo thay đổi sau huấn luyện, sau đó đối chiếu hai phương pháp trên cùng tập câu hỏi bằng Numeric Exact Match, thời gian và VRAM đỉnh. E5 sẽ kiểm tra bước cập nhật sampled PKL trên LLaDA-8B ở đầu GĐ2. [Master Design](06_MASTER_DESIGN.md)
