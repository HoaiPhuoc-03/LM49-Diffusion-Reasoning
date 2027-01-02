# Notebooks Thực nghiệm (Kaggle GPU Tesla T4)

Thư mục lưu toàn bộ notebook Kaggle sạch dùng để tái lập huấn luyện, đánh giá và kiểm định kỹ thuật cho đề tài **LM49 – Training Diffusion Language Models for Reasoning Using Pseudo-Likelihood Functions** trên `GSAI-ML/LLaDA-8B-Instruct` (QLoRA NF4 4-bit, `GPU T4 x2`). Toàn bộ log chạy thật, `metrics.jsonl`, adapter và tệp dự đoán JSONL được lưu công khai trên Google Drive theo từng cột liên kết dưới đây.

## 1. Các notebook thực nghiệm chính

| Notebook | Chức năng | Bằng chứng log & kết quả chạy thật (Google Drive) |
|---|---|---|
| [`train_mean_field.ipynb`](train_mean_field.ipynb) | Huấn luyện baseline **Adapted Diffu-GRPO (`mean_field`)** trên 480 prompt GSM8K (`G=2, μ=2, seed=42`) | [Drive `phase2_train_mean_field_thi/`](https://drive.google.com/drive/folders/1-KFqN2fp6ru6ldlErXvDyNylmd9ch9Rl) · Adapter `4a96e39c...91cdf` |
| [`train_sampled_pkl.ipynb`](train_sampled_pkl.ipynb) | Huấn luyện **Sampled PKL (`K=8, microbatch_size=2`)** trên cùng 480 prompt GSM8K | [Drive `phase2_train_sampled_pkl_phong/`](https://drive.google.com/drive/folders/1fbrGRBVNxrjo9XY9dupxC7Muv_4L0q0Q) · Adapter `ee2c2585...bae93` |
| [`eval_gsm8k_en200.ipynb`](eval_gsm8k_en200.ipynb) | Đánh giá giải mã greedy 3 checkpoint (`Base`, `Adapted Diffu-GRPO`, `Sampled PKL`) trên `test_200_seed42.jsonl` ($N=200$) | [Drive `task_c_results/`](https://drive.google.com/drive/folders/1oEBXpz_Jc17KJPNoTdA5a1DssE0Mx4M0) (`base/adapted/sampled.jsonl`) |
| [`eval_vi_gsm8k50.ipynb`](eval_vi_gsm8k50.ipynb) | Đánh giá mở rộng đa ngôn ngữ zero-shot (`EN → VI`) cho cùng 3 checkpoint trên `vi_test_50_seed42.jsonl` ($N=50$) | [Drive `task_c_vi_results/`](https://drive.google.com/drive/folders/1SfJKKtYZcULIGL_tUfi0-0MEQD6iZXuc) (`base/adapted/sampled_vi.jsonl`) |

## 2. Các notebook kiểm định kỹ thuật (`verification/`)

| Notebook | Chức năng | Bằng chứng log chạy thật (Google Drive) |
|---|---|---|
| [`verification/verify_runtime_t4.ipynb`](verification/verify_runtime_t4.ipynb) | Kiểm định CUDA/NF4 trên Kaggle T4, tái lập E3, kiểm tra Gumbel `float64` và `no_grad()` | [Drive `phase2_e5_runtime_thi/`](https://drive.google.com/drive/folders/1oXfyv79UWSY1y9M0TFxr8ui1DAVUyECw) |
| [`verification/verify_e5_and_resume.ipynb`](verification/verify_e5_and_resume.ipynb) | Kiểm định E5 10 prompt và xác minh lưu/khôi phục nguyên tử (`checkpoint`/`resume`) | [Drive `phase2_e5_runtime_thi/`](https://drive.google.com/drive/folders/1oXfyv79UWSY1y9M0TFxr8ui1DAVUyECw) |
| [`verification/verify_k8_microbatch.ipynb`](verification/verify_k8_microbatch.ipynb) | Kiểm định smoke `K=8, microbatch_size=2` (VRAM đỉnh) và `grad_scaler_init_scale=32768` | [Drive `phase2_k8_smoke_phuoc/`](https://drive.google.com/drive/folders/1jTPcYfMFJnFMNTB0oYN3p7pXnnF4nmb1) |
