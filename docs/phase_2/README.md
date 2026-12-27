# Giai đoạn 2 – Cài đặt, Thực nghiệm và Phân tích

Thư mục lưu toàn bộ tài liệu kỹ thuật, giao thức thực nghiệm, chi phí GPU và phân tích kết quả của **Giai đoạn 2** (đã hoàn tất tại mốc `v0.2.0-phase-2`).

## Danh mục tài liệu

| Tài liệu | Nội dung chính |
|---|---|
| [07_IMPLEMENTATION_SPEC.md](07_IMPLEMENTATION_SPEC.md) | Đặc tả giao diện các module trong `src/lm49/` |
| [EXPERIMENT_PROTOCOL.md](EXPERIMENT_PROTOCOL.md) | Giao thức thực nghiệm khóa (dữ liệu, siêu tham số, ngân sách GPU và kiểm định smoke `K=8`) |
| [E5_AND_RUNTIME.md](E5_AND_RUNTIME.md) | Kiểm định runtime LLaDA trên Kaggle T4, thử nghiệm E5 và cơ chế save/resume |
| [EVALUATION.md](EVALUATION.md) | Quy trình chuẩn bị GSM8K, sinh đánh giá có resume và so sánh ghép cặp |
| [METHOD_CHECKS.md](METHOD_CHECKS.md) | Kiểm chứng công thức Sampled PKL / Mean-field, microbatch gradient và động học 480 prompt |
| [TRAIN_COST.md](TRAIN_COST.md) | Nhật ký huấn luyện chính thức, bảng chi phí GPU từng pha và kiểm tra khởi tạo LoRA |
| [RESULTS_AND_ANALYSIS.md](RESULTS_AND_ANALYSIS.md) | Tổng hợp kết quả 200 câu test tiếng Anh, kiểm định thống kê, phân tích lỗi định tính và trả lời RQ1–RQ3 |
| [VI_CROSS_LINGUAL_ANALYSIS.md](VI_CROSS_LINGUAL_ANALYSIS.md) | Đánh giá mở rộng đa ngôn ngữ zero-shot (`EN → VI`) trên `Vi-GSM8K-50`, kiểm toán CPU và phân tích lỗi tiếng Việt |
| [KIET_E5_REVIEW.md](KIET_E5_REVIEW.md) | Đối chiếu thủ công 40/40 lời giải rollout E5 |
