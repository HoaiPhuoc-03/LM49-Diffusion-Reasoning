# LM49 – Huấn luyện Mô hình Ngôn ngữ Khuếch tán cho Suy luận bằng Hàm Giả hợp lý (Pseudo-Likelihood)

Đồ án cuối kỳ môn **Xử lý Ngôn ngữ Tự nhiên** — Khoa Công nghệ Thông tin, Trường Đại học Khoa học Tự nhiên, ĐHQG-HCM (HCMUS).

## Thành viên thực hiện

| Họ và tên | Mã số sinh viên |
|---|---|
| **Nguyễn Hoài Phước** | `24122022` |
| **Phan Thế Phong** | `24122009` |
| **Nguyễn Nhân Kiệt** | `24120357` |
| **Quảng Đại Bảo Thi** | `24122053` |

## 1. Tổng quan nghiên cứu

Đề tài **LM49** (*Training Diffusion Language Models for Reasoning Using Pseudo-Likelihood Functions*) khảo sát hậu huấn luyện học tăng cường (RL post-training) cho **Masked Diffusion Language Models (dLLMs)** nhằm cải thiện khả năng suy luận toán học mà không cần đánh giá trực tiếp xác suất đồng thời (joint sequence likelihood) vốn tốn kém trong quá trình khử nhiễu nhiều bước.

Lấy cảm hứng từ **PADRE** (Shankar, EACL 2026), nhóm xây dựng quy trình thực nghiệm đối chứng chặt trên mô hình **`GSAI-ML/LLaDA-8B-Instruct`** (QLoRA NF4 4-bit, FP16, LoRA `r=32, α=64`, `41,94M` tham số huấn luyện) và tập dữ liệu **`openai/gsm8k`** (`main`, tiếng Anh), so sánh trực tiếp ba cấu hình trên cùng tập kiểm thử cố định ($N = 200$ câu, `test_200_seed42.jsonl`):

1. **`Base`**: `LLaDA-8B-Instruct` nguyên bản trước hậu huấn luyện.
2. **`Adapted Diffu-GRPO` (`mean_field`)**: Baseline che toàn bộ lời giải trong một lượt forward (một bước mean-field), dùng chung vòng lặp GRPO, dữ liệu, phần thưởng và siêu tham số.
3. **`Sampled PKL` (`K=8, mb=2`)**: Phương pháp giả hợp lý lấy mẫu $K = 8$ vị trí nội dung khác nhau bằng bản sao che đơn token tường minh (không rò rỉ chú ý nhiều tầng) kết hợp tích lũy gradient theo chunked microbatch (`microbatch_size = 2`) để kiểm soát VRAM trên GPU T4.

## 2. Kết quả chính (`test_200_seed42.jsonl`, $N = 200$)

Cả hai nhánh RL được huấn luyện trên cùng `480` prompt (`G = 2`, `μ = 2`, `lr = 3e-6`, `kl_coef = 0`, `seed = 42`) trên Kaggle NVIDIA Tesla T4 (14,56 GiB) và đánh giá bằng giải mã greedy (`gen_length = 256`, `steps = 128`, `block_length = 32`, `temperature = 0,0`) với bộ chấm số học chặt.

| Mô hình | Đúng / 200 | Accuracy (%) | Wilson 95% CI (%) | Parse Rate (%) | Acc \| Parse OK (%) | $\Delta$ vs. Base (McNemar $p$) | Train thuần | Tối ưu / signal | Peak VRAM | Eval 200 câu |
|---|---:|---:|---|---:|---:|---|---:|---:|---:|---:|
| **`Base`** | 147 / 200 | **73,50** | `[66,98; 79,13]` | 88,50 | **83,05** | — | — | — | — | 4,03 h |
| **`Adapted Diffu-GRPO`** (`mean_field`) | 142 / 200 | **71,00** | `[64,36; 76,85]` | **90,50** | 78,45 | `-2,50 pp` (`0,5515`) | **9,59 h** | **4,17 s** | 11,08 GiB | 4,64 h |
| **`Sampled PKL`** (`K=8, mb=2`) | 147 / 200 | **73,50** | `[66,98; 79,13]` | 90,00 | 81,67 | `0,00 pp` (`1,0000`) | **11,30 h** | **34,28 s** | **10,85 GiB** | 4,84 h |

**Ba phát hiện chính** *(chi tiết tại [docs/phase_2/RESULTS_AND_ANALYSIS.md](docs/phase_2/RESULTS_AND_ANALYSIS.md))*:
- **Ổn định tối ưu vs. trượt chính sách:** Ở ngân sách `480` prompt (~250 bước cập nhật, chưa có chênh lệch ý nghĩa thống kê, `Sampled PKL` vs. `Adapted Diffu-GRPO` = `+2,50 pp`, $p = 0{,}5224$), `Sampled PKL` giữ nguyên độ chính xác của `Base` với `0` bước tràn FP16 và `0%` PPO clipping (`51,5%` câu đổi văn bản gốc), trong khi `Adapted Diffu-GRPO` có trung vị norm gradient lớn hơn ~14× (`3,10` vs. `0,217`), làm đổi `82,0%` văn bản gốc và kéo `Acc | Parse OK` giảm `-4,60 pp` (`83,05% → 78,45%`).
- **Suy giảm gradient do xác suất gần tuyệt đối (*Near-Certainty Attenuation*) & hiệu ứng định dạng:** Trong `Sampled PKL`, `89,5%` vị trí che đơn có $p \ge 0{,}99$ (nhờ ngữ cảnh hai chiều sạch). Đồng thời, **69%–75%** ca sửa đúng ở cả hai nhánh RL (`9/13` ở PKL, `15/20` ở mean-field) đến từ việc sửa lỗi định dạng parser chặt (`parse_rate` tăng từ `88,5%` lên `90,0%–90,5%`) hơn là cải thiện lập luận số học.
- **Đánh đổi chi phí tính toán:** Pha tối ưu của `Sampled PKL` (`K = 8`) tốn thời gian gấp **8,22×** mỗi nhóm tín hiệu (`34,28 s` vs. `4,17 s`), nhưng vì pha sinh rollout chiếm `88,8%–98,6%` thời gian chạy nên tổng thời gian train thuần chỉ tăng **+17,8%** (`11,30 h` vs. `9,59 h`), còn VRAM đỉnh **thấp hơn** (`10,85` vs. `11,08 GiB`) nhờ chunked microbatch backward.

## 3. Cấu trúc kho mã nguồn

Xem chi tiết đầy đủ tại [docs/REPOSITORY_STRUCTURE.md](docs/REPOSITORY_STRUCTURE.md).

```text
LM49-Diffusion-Reasoning/
├── configs/        # Cấu hình YAML dùng chung (train, model, data, eval)
├── src/lm49/       # Mã nguồn cốt lõi (datasets, models, methods, training, evaluation, utils)
├── scripts/        # CLI chuẩn bị dữ liệu, huấn luyện, đánh giá và phân tích thống kê CPU
├── notebooks/      # Các notebook Kaggle T4 chạy thực nghiệm chính thức
├── tests/          # Bộ kiểm thử đơn vị & tích hợp trên CPU
├── docs/           # Báo cáo nghiên cứu, thiết kế, giao thức, chi phí và phân tích kết quả
├── poc/            # Kiểm chứng PoC và đối chiếu bộ chấm toán học
└── report/         # Báo cáo cuối kỳ định dạng ACL Short Paper (tiếng Anh, PDF)
```

## 4. Cài đặt môi trường

### Môi trường CPU (kiểm thử đơn vị, chấm điểm & phân tích thống kê)
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install pyyaml -r requirements.txt
```

### Môi trường GPU (Kaggle 2× Tesla T4, Python 3.13, PyTorch 2.11.0+cu130)
```bash
python -m pip install -r requirements-gpu.txt
```

## 5. Hướng dẫn tái lập thực nghiệm

### 5.1. Kiểm thử đơn vị & đối chiếu bộ chấm trên CPU
```bash
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python poc/scripts/audit_e3_math.py
```

### 5.2. Chuẩn bị dữ liệu GSM8K
```bash
PYTHONPATH=src python scripts/prepare_data.py \
  --train-jsonl <PATH>/gsm8k-main-train.jsonl \
  --e3-jsonl poc/evidence/run_20261211T0053Z/e3_generations_g128_s64_b32.json \
  --test-jsonl <PATH>/gsm8k-main-test.jsonl \
  --output-dir <OUT_DIR>/gsm8k-main-prepared
```

### 5.3. Huấn luyện đối chứng 2 nhánh (Kaggle T4)
Cả hai nhánh dùng chung một lệnh và cùng `configs/train.yaml`, chỉ thay đổi `--estimator`:
```bash
# Nhánh Sampled PKL (K = 8, microbatch_size = 2)
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python scripts/train.py \
  --config configs/train.yaml --estimator sampled_pkl \
  --train-jsonl <DATA_DIR>/train.jsonl --seed 42 \
  --run-id 20261221_train_sampled_pkl_k8_n480_s42 --output-dir <OUT_DIR>

# Nhánh Adapted Diffu-GRPO (Mean-field)
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src python scripts/train.py \
  --config configs/train.yaml --estimator mean_field \
  --train-jsonl <DATA_DIR>/train.jsonl --seed 42 \
  --run-id 20261221_train_mean_field_n480_s42 --output-dir <OUT_DIR>
```
Notebook Kaggle tương ứng: [notebooks/phase2_train_sampled_pkl_kaggle.ipynb](notebooks/phase2_train_sampled_pkl_kaggle.ipynb) và [notebooks/phase2_train_kaggle.ipynb](notebooks/phase2_train_kaggle.ipynb).

### 5.4. Đánh giá 3 checkpoint trên tập test 200 câu
```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python scripts/generate_evaluation.py \
  --data <DATA_DIR>/test_200_seed42.jsonl --seed 42 --device 0 --base \
  --output <EVAL_DIR>/base.jsonl

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python scripts/generate_evaluation.py \
  --data <DATA_DIR>/test_200_seed42.jsonl --seed 42 --device 0 \
  --adapter <ADAPTER_DIR> --output <EVAL_DIR>/<model>.jsonl
```
Notebook Kaggle tương ứng: [notebooks/phase2_eval_task_c_kaggle.ipynb](notebooks/phase2_eval_task_c_kaggle.ipynb).

### 5.5. Chấm lại & phân tích thống kê độc lập trên CPU
```bash
PYTHONPATH=src python scripts/compare_runs.py \
  Base=<EVAL_DIR>/base.jsonl Adapted-Diffu-GRPO=<EVAL_DIR>/adapted.jsonl Sampled-PKL=<EVAL_DIR>/sampled.jsonl \
  --baseline Base --expected-ids <DATA_DIR>/test_200_seed42.jsonl --output <EVAL_DIR>/comparison_Base.json

PYTHONPATH=src python scripts/analyze_task_c.py \
  --base <EVAL_DIR>/base.jsonl --adapted <EVAL_DIR>/adapted.jsonl --sampled <EVAL_DIR>/sampled.jsonl \
  --expected-ids <DATA_DIR>/test_200_seed42.jsonl
```

## 6. Dữ liệu, Checkpoint & Tài liệu chính

- **Kho lưu trữ hiện vật trên Google Drive**: [Thư mục LM49 trên Google Drive](https://drive.google.com/drive/folders/1Mie9v9vdk3z3Mu7DCRKvY-sH98L1bo3i) gồm:
  - `datasets/gsm8k-main-prepared/`: tập train/dev/test và tập kiểm thử cố định `test_200_seed42.jsonl` (SHA-256: `0420bfb8f1068b8d94e6e0e90781098098a8e7dff01d07a80259b68816945cff`).
  - `checkpoints/`: hai adapter LoRA chính thức — `Adapted Diffu-GRPO` (`4a96e39c...91cdf`) và `Sampled PKL` (`ee2c2585...bae93`).
  - `large_outputs/`: nhật ký huấn luyện và toàn bộ dự đoán 200 câu test (`task_c_results/`).
  - `final_submission/`: gói nén mã nguồn, dữ liệu và notebook nộp cuối kỳ.
- **Tài liệu kỹ thuật chính**:
  - Thiết kế hệ thống: [docs/phase_1/06_MASTER_DESIGN.md](docs/phase_1/06_MASTER_DESIGN.md)
  - Giao thức thực nghiệm khóa: [docs/phase_2/EXPERIMENT_PROTOCOL.md](docs/phase_2/EXPERIMENT_PROTOCOL.md)
  - Kiểm chứng phương pháp & estimator: [docs/phase_2/METHOD_CHECKS.md](docs/phase_2/METHOD_CHECKS.md)
  - Chi phí huấn luyện & động học GPU: [docs/phase_2/TRAIN_COST.md](docs/phase_2/TRAIN_COST.md)
  - Kết quả thực nghiệm & phân tích lỗi: [docs/phase_2/RESULTS_AND_ANALYSIS.md](docs/phase_2/RESULTS_AND_ANALYSIS.md)

## 7. Tài liệu tham khảo & Nguồn kế thừa

- **PADRE**: Shiv Shankar (2026). *Pseudo-Likelihood Training for Reasoning Diffusion Language Models*. Proceedings of EACL 2026, pp. 5514–5529. https://aclanthology.org/2026.eacl-long.257/
- **d1 / diffu-GRPO**: Siyan Zhao et al. (2025). *d1: Scaling Reasoning in Diffusion Large Language Models via Reinforcement Learning*. arXiv:2504.12216. https://github.com/dllm-reasoning/d1
- **LLaDA-8B-Instruct**: Shen Nie et al. (2025). *Large Language Diffusion Models*. https://huggingface.co/GSAI-ML/LLaDA-8B-Instruct
- **GSM8K**: Karl Cobbe et al. (2021). *Training Verifiers to Solve Math Word Problems*. https://huggingface.co/datasets/openai/gsm8k
- **Thư viện mã nguồn mở**: PyTorch, Hugging Face Transformers, PEFT (LoRA), bitsandbytes (NF4 4-bit), và ACL Style Files (`acl-org/acl-style-files`).
