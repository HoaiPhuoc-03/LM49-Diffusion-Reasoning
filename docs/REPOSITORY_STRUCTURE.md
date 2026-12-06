# Cấu trúc repository

| Thư mục | Nội dung |
| --- | --- |
| `.github/` | Mẫu issue và pull request dùng khi làm việc nhóm. |
| `configs/` | Cấu hình cần quản lý phiên bản để chạy lại hệ thống hoặc thực nghiệm. |
| `data/` | Dữ liệu cục bộ theo ba nhóm raw, processed và splits. Git lưu hướng dẫn, metadata và script xử lý dữ liệu phù hợp. |
| `docs/` | Kế hoạch, khảo sát, thiết kế, quyết định nghiên cứu và tài liệu từng giai đoạn. |
| `references/` | Thông tin trích dẫn và liên kết tới tài liệu gốc. |
| `src/lm49/` | Mã triển khai chính thức, gồm `models/`, `datasets/`, `methods/`, `training/`, `evaluation/` và `utils/`. |
| `poc/` | Mã và notebook kiểm chứng tính khả thi trong GĐ1. `poc/results/` dành cho bằng chứng từ các lần chạy PoC. |
| `experiments/` | Thiết lập, lệnh chạy và kịch bản thực nghiệm có thể tái lập. |
| `notebooks/` | Notebook khám phá và phân tích dùng chung. Notebook phục vụ PoC đặt trong `poc/notebooks/`. |
| `scripts/` | Script chạy tác vụ chung, chẳng hạn chuẩn bị dữ liệu hoặc gọi pipeline. |
| `tests/` | Kiểm thử mã trong `src/` và pipeline. |
| `outputs/` | Checkpoint, log, bảng kết quả và hình được sinh ra khi chạy. |
| `report/` | Nguồn báo cáo học thuật, tài liệu đóng gói và hướng dẫn nộp cuối kỳ. |

Ví dụ, phép thử nhỏ để xác nhận một thao tác khả thi thuộc `poc/`. Khi nhóm triển khai thao tác đó cho cả pipeline, mã dùng chung thuộc `src/`, hướng dẫn chạy phép so sánh thuộc `experiments/`, còn số liệu và hình được tạo từ lần chạy nằm trong `outputs/`. Lý do chọn phương án được ghi ở `docs/`. Báo cáo học thuật tổng hợp phương pháp và kết quả nằm trong `report/`.

Nhóm có thể cập nhật cấu trúc khi Master Design xác định các giao diện và luồng dữ liệu cần thiết.
