# Kiểm chứng Khả thi & Bộ chấm (Proof of Concept — LM49)

Thư mục lưu các script kiểm chứng kỹ thuật, bản vá tương thích Kaggle T4 và bằng chứng đối chiếu bộ chấm toán học dùng chung của đề tài **LM49**. Mọi lệnh dưới đây chạy từ thư mục gốc kho mã nguồn.

## 1. Kiểm chứng công thức PADRE & rò rỉ chú ý nhiều tầng (CPU)

Kiểm thử công thức giả hợp lý, mặt nạ đường chéo và hiện tượng rò rỉ chú ý từ tầng Transformer thứ 2 trên mô hình nhỏ bằng PyTorch CPU ([Báo cáo 19 kiểm thử](PADRE_POC_EVIDENCE.md)):

```bash
python3 poc/scripts/padre_poc.py
python3 -m pytest -q poc/scripts/test_padre_poc.py
```

## 2. Khảo sát tokenizer & tính khả thi LLaDA-8B NF4 trên Kaggle T4

| Hạng mục | Môi trường | Tệp chính | Bằng chứng |
|---|---|---|---|
| **E0** — Độ phủ tokenizer & độ dài prompt (`gsm8k`, `vi_gsm8k`) | CPU | `scripts/check_tokenizer_coverage.py`, `configs/poc_cpu.json` | [e0_tokenizer_summary.json](evidence/e0_tokenizer_summary.json) |
| **E1–E3** — Nạp LLaDA-8B-Instruct NF4 4-bit, LoRA & sinh GSM8K | Kaggle T4 | `notebooks/poc_gpu_llada.ipynb` | [run_20261211T0053Z/](evidence/run_20261211T0053Z/) |
| **E4** — Bước cập nhật diffu-GRPO thực tế trên T4 | Kaggle T4 | `notebooks/poc_gpu_e4.ipynb`, `patches/d1_kaggle_t4.patch` | [Lượt 1](evidence/e4_run_20261211T0247Z/e4_summary.json) · [Lượt 2](evidence/e4_run_20261211T0316Z/e4_summary.json) |

Kiểm thử đơn vị cho công cụ phân tích tokenizer:

```bash
python3 -m unittest discover -s tests -p 'test_tokenizer_coverage.py'
```

*Ghi chú:* Bản vá [`patches/d1_kaggle_t4.patch`](patches/d1_kaggle_t4.patch) bổ sung cờ `--fp16`, chia chunk `logps_chunk_size` và chuẩn hóa seed số nguyên cho mã gốc `d1` (`faf85d6`) trên Python ≥ 3.11.

## 3. Đối chiếu bộ chấm toán học & phần thưởng dùng chung

Hệ thống sử dụng chung [bộ chấm số học chặt](../src/lm49/evaluation/math_answers.py) cho cả [hàm thưởng huấn luyện](../src/lm49/training/rewards.py) và [bộ đánh giá](../src/lm49/evaluation/evaluate_math.py). Kiểm chứng đối chiếu với [đáp án kiểm duyệt thủ công](fixtures/e3_manual_answers.json) đạt **40/40 lời giải trùng khớp** trên 20 câu dev E3 (`14/20` ở 128 token và `17/20` ở 256 token):

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_math_scoring.py' -v
PYTHONPATH=src python3 poc/scripts/audit_e3_math.py
```

Kiểm thử smoke bộ đánh giá sơ bộ ([kết quả](RELATED_WORK_EVAL_SMOKE.md)):

```bash
python3 -m unittest poc.test_evaluate_math -v
```
