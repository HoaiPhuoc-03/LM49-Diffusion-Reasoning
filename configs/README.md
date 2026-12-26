# Cấu hình Thực nghiệm (`configs/`)

Thư mục chứa toàn bộ tệp cấu hình dùng chung cho dữ liệu, mô hình, huấn luyện và đánh giá.

| Tệp cấu hình | Vai trò |
|---|---|
| [train.yaml](train.yaml) | Cấu hình huấn luyện RL chính thức (`480` prompt, `G=2`, `K=8`, `microbatch_size=2`, `μ=2`, `lr=3e-6`, `grad_scaler_init_scale=32768.0`, `seed=42`). Chọn nhánh qua `--estimator sampled_pkl` hoặc `--estimator mean_field`. |
| [model.yaml](model.yaml) | Cấu hình mô hình `GSAI-ML/LLaDA-8B-Instruct` (revision khóa, NF4 4-bit, FP16, LoRA `r=32, α=64`, token đặc biệt và preset sinh cho `train` / `eval`). |
| [data.yaml](data.yaml) | Quy ước chuẩn bị tập `openai/gsm8k` (`main`), danh sách ID ổn định và chia tập train/dev/test. |
| [eval.yaml](eval.yaml) | Cấu hình mặc định cho quy trình đánh giá và so sánh ghép cặp. |
| [e5.yaml](e5.yaml) | Cấu hình thử nghiệm kiểm định pipeline ban đầu (10 prompt dev, E5). |
| [sampled_pkl.yaml](sampled_pkl.yaml) | Cấu hình chạy thử nghiệm cục bộ `scripts/train_sampled_pkl.py` trên CPU. |
| [poc_cpu.json](poc_cpu.json) | Tham số kiểm thử PoC trên mô hình nhỏ bằng CPU. |
