# GĐ1 – Nghiên cứu và thiết kế LM49

Cả bốn thành viên đã thống nhất [Master Design](06_MASTER_DESIGN.md) ngày 12/12/2026. Đây là tài liệu triển khai cho GĐ2. Các tài liệu bên dưới ghi lại căn cứ cho từng quyết định.

| Tài liệu | Phụ trách | Nội dung |
| --- | --- | --- |
| [01 · Problem Definition](01_PROBLEM_DEFINITION.md) | Phước | Bài toán, phạm vi và ba câu hỏi nghiên cứu |
| [02 · Literature Review](02_LITERATURE_REVIEW.md) | Tổng hợp từ Phong và Kiệt | Lý do chọn phương pháp và đối chứng |
| [02A · PADRE Review](02A_PADRE_REVIEW.md) | Phong | Cơ sở toán học, các biến thể PKL và kiểm chứng trên CPU |
| [02B · Related Work](02B_RELATED_WORK.md) | Kiệt | So sánh phương pháp và quy tắc đánh giá |
| [03 · Technical Survey](03_TECHNICAL_SURVEY.md) | Thi | Mô hình, bộ dữ liệu, mã d1 và môi trường |
| [04 · Solution Design](04_SOLUTION_DESIGN.md) | Phước | Phương án đề xuất, mục tiêu huấn luyện và đối chứng |
| [05 · Feasibility Report](05_FEASIBILITY_REPORT.md) | Thi | Số đo E0–E4, cấu hình đã chạy và giới hạn tài nguyên |
| [06 · Master Design](06_MASTER_DESIGN.md) | Phước tổng hợp, cả nhóm thống nhất | Kiến trúc, giao diện module, thực nghiệm và nghiệm thu GĐ2 |

[Hướng dẫn chạy PoC](../../poc/README.md) tập hợp mã kiểm tra và bằng chứng của cả bốn thành viên. Lượt chạy đầu GĐ2 sẽ kiểm chứng sampled PKL trên GPU và đo chi phí để chọn quy mô thực nghiệm.
