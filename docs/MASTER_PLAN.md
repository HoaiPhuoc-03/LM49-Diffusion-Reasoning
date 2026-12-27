# MASTER PLAN – LM49

**Đề tài LM49** – Training Diffusion Language Models for Reasoning Using Pseudo-Likelihood Functions.

Nhóm dùng PADRE làm tài liệu tham khảo và chọn phương pháp, mô hình, dữ liệu phù hợp với bài toán LM49.

| Giai đoạn | Nội dung chính | Đầu ra |
|---|---|---|
| GĐ1 – Nghiên cứu và thiết kế | Xác định bài toán, khảo sát phương pháp, kiểm chứng tính khả thi và chọn giải pháp. | Master Design + PoC |
| GĐ2 – Cài đặt, thực nghiệm và phân tích | Cài đặt pipeline, baseline và phương pháp; kiểm thử, huấn luyện, đánh giá đối chứng EN-200, mở rộng đánh giá zero-shot tiếng Việt (`Vi-GSM8K-50`) và phân tích kết quả. | Source code hoàn chỉnh + kết quả nghiên cứu |
| GĐ3 – Báo cáo và hoàn thiện | Viết báo cáo ACL Short Paper (tích hợp EN-200 và mở rộng `Vi-GSM8K-50`), chuẩn hóa mã nguồn và đóng gói nộp cuối kỳ (không vấn đáp). | Sản phẩm nộp cuối kỳ |

## GĐ1 – Nghiên cứu và thiết kế

- Khảo sát các phương pháp và thống nhất phương án dựa trên kết quả nghiên cứu.
- Kiểm chứng PoC, bao gồm ít nhất một bước cập nhật tham số thực tế nếu khả thi.
- Chốt kiến trúc, phương pháp, model, dataset, baseline và thiết kế thực nghiệm.
- Đối chiếu lịch nghiên cứu và tổng hợp Master Design trong kế hoạch nội bộ của nhóm.

## GĐ2 – Cài đặt, thực nghiệm và phân tích

- Cài đặt hệ thống theo Master Design, kiểm thử và chạy thử trước thực nghiệm chính.
- Huấn luyện, đánh giá baseline và phương pháp lựa chọn với thiết lập đối chứng phù hợp.
- Phân tích định lượng, định tính, lỗi, chi phí và hạn chế; điều chỉnh và chạy lại nếu cần.
- Lưu cấu hình, seed, log và kết quả thực tế; không công bố kết quả chưa kiểm chứng.

## GĐ3 – Báo cáo và hoàn thiện

- Báo cáo tiếng Anh theo ACL Short Paper, tối đa 4 trang nội dung chính (không tính References và Appendix, mục tiêu ~7 trang tổng, < 10 trang), nộp PDF.
- Hoàn thiện source code, README, notebook và đóng gói dữ liệu (gồm cả `Vi-GSM8K-50`), mã nguồn và kết quả lên Google Drive; ghi link trong báo cáo.
- Kiểm tra cuối toàn bộ sản phẩm (không có seminar và không có vấn đáp).

Hạn nộp chính thức là **23:59 ngày 07/01** (đã dời từ 31/12).

## Lưu trữ

GitHub lưu mã nguồn, tài liệu kỹ thuật và cấu hình thực nghiệm. Google Drive của nhóm lưu dữ liệu lớn trong `datasets/`, checkpoint trong `checkpoints/`, kết quả và log dung lượng lớn trong `large_outputs/`, và gói nộp cuối kỳ trong `final_submission/`.
