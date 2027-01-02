# Notebooks Thực nghiệm (Kaggle GPU Tesla T4)

Thư mục lưu toàn bộ notebook Kaggle sạch dùng để tái lập huấn luyện, đánh giá và kiểm định kỹ thuật cho đề tài **LM49 – Training Diffusion Language Models for Reasoning Using Pseudo-Likelihood Functions** trên `GSAI-ML/LLaDA-8B-Instruct` (QLoRA NF4 4-bit, `GPU T4 x2`). Các tệp dữ liệu đã chuẩn bị và đầu ra đánh giá đi kèm được đóng gói trong gói nộp cuối kỳ trên Google Drive.

## 1. Các notebook thực nghiệm chính

| Notebook | Chức năng | Đầu ra chính |
|---|---|---|
| [`train_mean_field.ipynb`](train_mean_field.ipynb) | Huấn luyện baseline **Adapted Diffu-GRPO (`mean_field`)** trên 480 prompt GSM8K (`G=2, μ=2, seed=42`) | Adapter LoRA `4a96e39c...91cdf` & nhật ký huấn luyện |
| [`train_sampled_pkl.ipynb`](train_sampled_pkl.ipynb) | Huấn luyện **Sampled PKL (`K=8, microbatch_size=2`)** trên cùng 480 prompt GSM8K | Adapter LoRA `ee2c2585...bae93` & nhật ký huấn luyện |
| [`eval_gsm8k_en200.ipynb`](eval_gsm8k_en200.ipynb) | Đánh giá giải mã greedy 3 checkpoint (`Base`, `Adapted Diffu-GRPO`, `Sampled PKL`) trên `test_200_seed42.jsonl` ($N=200$) | `task_c_results/{base,adapted,sampled}.jsonl` |
| [`eval_vi_gsm8k50.ipynb`](eval_vi_gsm8k50.ipynb) | Đánh giá mở rộng đa ngôn ngữ zero-shot (`EN → VI`) cho cùng 3 checkpoint trên `vi_test_50_seed42.jsonl` ($N=50$) | `task_c_vi_results/{base_vi,adapted_vi,sampled_vi}.jsonl` |

## 2. Các notebook kiểm định kỹ thuật (`verification/`)

| Notebook | Chức năng |
|---|---|
| [`verification/verify_runtime_t4.ipynb`](verification/verify_runtime_t4.ipynb) | Kiểm định môi trường CUDA/NF4 trên Kaggle T4, tái lập E3, kiểm tra Gumbel `float64` và `no_grad()` |
| [`verification/verify_e5_and_resume.ipynb`](verification/verify_e5_and_resume.ipynb) | Kiểm định E5 10 prompt và xác minh lưu/khôi phục nguyên tử (`checkpoint`/`resume`) |
| [`verification/verify_k8_microbatch.ipynb`](verification/verify_k8_microbatch.ipynb) | Kiểm định smoke `K=8, microbatch_size=2` (VRAM đỉnh) và `grad_scaler_init_scale=32768` |
