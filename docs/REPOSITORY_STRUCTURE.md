# Cấu trúc Kho Mã nguồn (LM49)

Tài liệu mô tả tổ chức thư mục và vai trò của từng thành phần trong repository **LM49 – Diffusion Language Models for Reasoning**.

## Cây thư mục chính

```text
LM49-Diffusion-Reasoning/
├── README.md                           # Tổng quan đồ án, kết quả chính và hướng dẫn tái lập
├── requirements.txt                    # Phụ thuộc nhẹ cho phân tích tokenizer trên CPU
├── requirements-gpu.txt                # Phụ thuộc GPU đã kiểm chứng trên Kaggle Tesla T4
├── pyproject.toml                      # Cấu hình gói Python `lm49`
├── configs/                            # Toàn bộ tệp cấu hình YAML/JSON cho dữ liệu, model, train và eval
├── data/                               # Tài liệu dữ liệu & tập chia gọn có manifest SHA-256 (`splits/vi_test_50_seed42.jsonl`)
├── src/lm49/                           # Mã nguồn thư viện cốt lõi
│   ├── datasets/                       # Chuẩn bị GSM8K, tạo ID ổn định và prompt chat template
│   ├── models/                         # Tải LLaDA-8B-Instruct (NF4 + LoRA) và giải mã khuếch tán
│   ├── methods/                        # Sampled PKL, Mean-field estimator, clipped policy loss và microbatch
│   ├── training/                       # Vòng huấn luyện GRPO, reward, advantage và checkpoint/resume
│   ├── evaluation/                     # Bộ chấm số học chặt, sinh đánh giá có resume và so sánh ghép cặp
│   └── utils/                          # Nạp cấu hình, đo thời gian và VRAM theo từng pha
├── scripts/                            # Giao diện dòng lệnh (CLI) cho toàn bộ pipeline
│   ├── prepare_data.py                 # Tạo train/dev/test và manifest SHA-256
│   ├── train.py                        # Huấn luyện dùng chung cho cả Sampled PKL và Adapted Diffu-GRPO
│   ├── train_sampled_pkl.py            # Script thử nghiệm nhanh Sampled PKL trên CPU
│   ├── generate_evaluation.py          # Sinh dự đoán có hỗ trợ resume và ghi provenance đầy đủ
│   ├── evaluate.py                     # Chấm điểm độc lập một tệp dự đoán JSONL
│   ├── compare_runs.py                 # So sánh ghép cặp nhiều mô hình trên cùng danh sách ID
│   ├── analyze_task_c.py               # Tính Wilson 95% CI, McNemar exact p, Bootstrap CI và phân rã lỗi (EN-200)
│   └── analyze_vi_transfer.py          # Kiểm toán CPU & phân tích chuyển giao đa ngôn ngữ EN → VI (Vi-GSM8K-50)
├── notebooks/                          # Các notebook Kaggle T4 (`train_*`, `eval_*`, `verification/` & `README.md`)
├── tests/                              # Bộ kiểm thử đơn vị và tích hợp trên CPU
├── docs/                               # Tài liệu nghiên cứu, thiết kế và báo cáo kết quả
│   ├── phase_1/                        # Nghiên cứu nền, khảo sát PADRE/related work và Master Design
│   ├── phase_2/                        # Giao thức thực nghiệm, kiểm chứng, chi phí và phân tích kết quả
│   └── phase_3/                        # Định hướng hoàn thiện báo cáo cuối kỳ và đóng gói nộp bài
├── poc/                                # Mã kiểm chứng PoC và đối chiếu bộ chấm toán học
└── report/                             # Mã nguồn LaTeX và PDF báo cáo ACL Short Paper (tiếng Anh)
```

## Phân tách lưu trữ GitHub và Google Drive

- **GitHub**: Lưu mã nguồn, cấu hình, bộ kiểm thử, notebook tái lập và tài liệu kỹ thuật.
- **Google Drive** ([Thư mục nhóm](https://drive.google.com/drive/folders/1Mie9v9vdk3z3Mu7DCRKvY-sH98L1bo3i)): Lưu các hiện vật dung lượng lớn gồm `datasets/` (`gsm8k-main-prepared/` và `vi-gsm8k-50/`), `checkpoints/` (hai adapter LoRA chính thức), `large_outputs/` (nhật ký train, kết quả `task_c_results/` và `task_c_vi_results/`), và `final_submission/` (gói nén nộp cuối kỳ).
