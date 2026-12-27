# Giai đoạn 3 – Báo cáo ACL và Đóng gói Nộp Cuối kỳ

Hạn nộp chính thức: **23:59 ngày 07/01** *(không có seminar và không có vấn đáp)*.

## Sản phẩm cuối kỳ

1. **Báo cáo khoa học (PDF, tiếng Anh)**: Trình bày theo đúng mẫu [ACL Short Paper](https://github.com/acl-org/acl-style-files) (`\usepackage[final]{acl}`), tối đa **4 trang nội dung chính** (không tính *References* và *Appendix*), tổng dung lượng mục tiêu ~7 trang (< 10 trang), sử dụng số liệu khóa từ [docs/phase_2/RESULTS_AND_ANALYSIS.md](../phase_2/RESULTS_AND_ANALYSIS.md) (tập chính EN-200) và [docs/phase_2/VI_CROSS_LINGUAL_ANALYSIS.md](../phase_2/VI_CROSS_LINGUAL_ANALYSIS.md) (mở rộng zero-shot đa ngôn ngữ `Vi-GSM8K-50` ở Mục 5, 6, 7, 9 và Appendix B).
2. **Gói hiện vật nộp trên Google Drive (`final_submission/`)**: Nén đầy đủ dữ liệu đã chuẩn bị (`datasets/gsm8k-main-prepared/` và `datasets/vi-gsm8k-50/`), mã nguồn sạch (`src/`, `scripts/`, `configs/`, `tests/`), các notebook Kaggle tái lập (`notebooks/`, gồm cả `phase2_eval_vi_gsm8k_kaggle.ipynb`) và kết quả đánh giá (`task_c_results/` và `task_c_vi_results/`); mở quyền truy cập công khai (*Viewer*) và gắn liên kết vào Mục 9 của báo cáo.

## Lịch trình thực hiện (27/12 – 07/01)

- **27/12 – 04/01**: Viết báo cáo PDF tiếng Anh trên LetX (mốc mềm hoàn thành nháp cá nhân `02/01`, rà soát chéo `03–04/01`).
- **05/01**: Tổng hợp toàn bài, cân chuẩn ≤ 4 trang chính và đóng gói sạch `final_submission/` lên Google Drive.
- **06/01**: Kiểm tra cuối toàn bộ PDF, số liệu, trích dẫn, test link ẩn danh và khóa GitHub (`v1.0.0-final`).
- **07/01**: Nộp bài chính thức trước 23:59.
