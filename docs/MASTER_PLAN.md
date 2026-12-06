# Kế hoạch tổng thể LM49

## Thông tin đề tài

- **Mã đề tài** LM49
- **Tên đề tài** Training Diffusion Language Models for Reasoning Using Pseudo-Likelihood Functions
- **Môn học** Xử lý ngôn ngữ tự nhiên, Trường Đại học Khoa học Tự nhiên, ĐHQG-HCM
- **Bài báo tham khảo chính** [PADRE, Shankar (EACL 2026)](https://aclanthology.org/2026.eacl-long.257/)
- **Kế hoạch chung của nhóm** [Tài liệu Google Docs](https://docs.google.com/document/d/1g48OB7YOEIxLhDV0KJmz83NoLCa1remrOKjhQrBxCcU/edit?tab=t.0)

## Định hướng nghiên cứu

Khảo sát cách dùng pseudo-likelihood để huấn luyện mô hình ngôn ngữ khuếch tán cho bài toán suy luận. Nhóm dùng PADRE làm điểm xuất phát và chọn phạm vi thực nghiệm dựa trên mục tiêu LM49, nguồn lực và kết quả kiểm chứng ở GĐ1. Lựa chọn về phương pháp, mô hình, dữ liệu, baseline và môi trường cần có căn cứ được ghi lại trong Master Design.

## Kế hoạch và nghiệm thu

| Giai đoạn | Mục tiêu | Đầu ra | Nguyên tắc nghiệm thu |
| --- | --- | --- | --- |
| [GĐ1 – Research & Design](phase_1/README.md) | Xác định bài toán, khảo sát phương pháp, kiểm chứng tính khả thi và chọn giải pháp | Master Design và PoC | Có câu hỏi nghiên cứu, căn cứ lựa chọn, bằng chứng PoC và phạm vi đủ rõ để bắt đầu cài đặt. |
| [GĐ2 – Implementation & Testing](phase_2/README.md) | Cài đặt phương pháp, baseline, pipeline và kiểm thử | Hệ thống hoàn chỉnh | Pipeline đã chọn chạy được và có hướng dẫn tái chạy cùng bằng chứng kiểm thử. |
| [GĐ3 – Experiment & Analysis](phase_3/README.md) | Huấn luyện, đánh giá, so sánh và phân tích | Kết quả nghiên cứu | Kết quả gắn với cấu hình và dữ liệu tương ứng, kèm phân tích định lượng và phân tích ví dụ đúng, sai. |
| [GĐ4 – Documentation & Submission](phase_4/README.md) | Viết báo cáo, chuẩn hóa mã nguồn, đóng gói và chuẩn bị vấn đáp | Sản phẩm nộp cuối kỳ | Báo cáo PDF tiếng Anh theo mẫu ACL Short Paper, phần chính tối đa bốn trang. Kiểm tra link đến gói mã nguồn, dữ liệu và notebook nếu có. |

## Trạng thái dự án

**Project Initialization / Research & Design.** Các mẫu tài liệu đã sẵn sàng để nhóm bắt đầu GĐ1.
