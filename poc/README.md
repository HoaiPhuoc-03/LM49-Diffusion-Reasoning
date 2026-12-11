# PoC GĐ1 – LM49

Chạy các lệnh dưới đây từ thư mục gốc repo. Xem [Master Design](../docs/phase_1/06_MASTER_DESIGN.md) để biết cách dùng kết quả trong GĐ2. Các tệp sinh ra trong `poc/results/` được giữ ở local.

## Phong – Kiểm tra PADRE trên CPU

Dùng Python với PyTorch bản CPU và pytest. Phong kiểm tra công thức, mask và bước cập nhật trên mô hình nhỏ. [Môi trường và kết quả 19 kiểm thử](PADRE_POC_EVIDENCE.md)

```bash
python3 poc/scripts/padre_poc.py
python3 -m pytest -q poc/scripts/test_padre_poc.py
```

## Thi – Khảo sát tokenizer, LLaDA-8B và diffu-GRPO

[Báo cáo khả thi](../docs/phase_1/05_FEASIBILITY_REPORT.md) · [Khảo sát kỹ thuật](../docs/phase_1/03_TECHNICAL_SURVEY.md)

| PoC | Chạy ở | File | Lệnh / cách chạy | Bằng chứng (commit) |
|---|---|---|---|---|
| E0 – tokenizer, độ dài prompt, `vi_gsm8k` | Laptop CPU | `scripts/check_tokenizer_coverage.py`, `../configs/poc_cpu.json` | `python3 poc/scripts/check_tokenizer_coverage.py --config configs/poc_cpu.json` (từ gốc repo, ≈ 8 s) | `evidence/e0_tokenizer_summary.json` |
| E1–E3 – môi trường, load 8B 4-bit, LoRA, sinh GSM8K | Kaggle T4 | `notebooks/poc_gpu_llada.ipynb` | Bật T4 x2 và Internet, sửa ô `CONFIG`, chọn Run All rồi tải `poc_results.zip` | `evidence/run_20261211T0053Z/` |
| E4 – bước cập nhật diffu-GRPO thật | Kaggle T4 | `notebooks/poc_gpu_e4.ipynb` (nhúng sẵn `patches/d1_kaggle_t4.patch` và `scripts/e4_train_step.py`) | Chạy như E1–E3 rồi tải `poc_e4_results.zip` | [Lượt 1](evidence/e4_run_20261211T0247Z/e4_summary.json) · [Lượt 2](evidence/e4_run_20261211T0316Z/e4_summary.json) |

### Chuẩn bị cho E0

- `.venv` với `huggingface_hub`, `tokenizers` theo [requirements.txt](../requirements.txt).
- Đặt zip dữ liệu giữa kỳ vào `data/raw/midterm/CV11_Data_batchD_v4.zip` (thư mục `data/` không được commit).
- Chạy test bằng `python3 -m unittest discover -s tests -p 'test_tokenizer_coverage.py'`.

### Chạy trên Kaggle

- Không dán token Hugging Face hay W&B vào notebook (model và dữ liệu đều công khai).
- Nếu Kaggle hỏi "Are you still there?", bấm "Continue editing".
- Tải file zip kết quả từ `/kaggle/working` trước khi bấm Stop session để giữ kết quả.

`patches/d1_kaggle_t4.patch` hỗ trợ cờ `--fp16`, chia nhỏ lượt tính log-prob bằng `logps_chunk_size` và chuyển seed sang số nguyên trên Python ≥ 3.11. Trong thư mục d1 tại commit `faf85d6`, chạy `git apply --check /path/to/LM49-Diffusion-Reasoning/poc/patches/d1_kaggle_t4.patch` với đường dẫn tới bản sao LM49 trên máy.

## Kiệt – Kiểm thử evaluator ban đầu

Ba mẫu tổng hợp dạng JSONL có các trường `id`, `reference` và `prediction`. Kết quả mong đợi là trích được 3/3 đáp án và chấm đúng 2/3. Bộ thử chạy trên CPU, dùng thư viện chuẩn Python. [Kết quả kiểm thử](RELATED_WORK_EVAL_SMOKE.md)

```bash
python3 -m unittest poc.test_evaluate_math -v
python3 poc/evaluate_math.py poc/fixtures/related_work_eval_smoke.jsonl --output poc/results/related_work_eval_smoke.json
```

## Phước – Đối chiếu reward và evaluator dùng chung

GĐ2 dùng [bộ chấm số](../src/lm49/evaluation/math_answers.py) cho cả [reward](../src/lm49/training/rewards.py) và [evaluator](../src/lm49/evaluation/evaluate_math.py). Để chạy lại đối chiếu trên CPU, dùng Python 3.10 trở lên. Script đọc hai tệp E3 qua `git show`, cần có commit `0e47f5a` trong lịch sử Git local.

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_math_scoring.py' -v
PYTHONPATH=src python3 poc/scripts/audit_e3_math.py
```

Báo cáo `poc/results/e3_scoring_audit.json` ghi kết quả theo ID. Reward và evaluator khớp với [đáp án đọc thủ công](fixtures/e3_manual_answers.json) trên 40/40 lời giải của 20 câu dev. Model trả lời đúng 14/20 ở 128 token và 17/20 ở 256 token. E5 sẽ kiểm tra tác động của reward lên bước cập nhật LoRA trên GPU ở đầu GĐ2.
