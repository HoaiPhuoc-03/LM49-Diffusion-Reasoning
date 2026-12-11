# PoC GĐ1 – LM49

## PoC GĐ1 (Thi) – cách chạy

Kết quả và kết luận: `docs/phase_1/05_FEASIBILITY_REPORT.md`. Khảo sát nền: `docs/phase_1/03_TECHNICAL_SURVEY.md`.

| PoC | Chạy ở | File | Lệnh / cách chạy | Bằng chứng (commit) |
|---|---|---|---|---|
| E0 – tokenizer, độ dài prompt, `vi_gsm8k` | Laptop CPU | `scripts/check_tokenizer_coverage.py`, `../configs/poc_cpu.json` | `.venv/Scripts/python.exe poc/scripts/check_tokenizer_coverage.py --config configs/poc_cpu.json` (từ gốc repo, ≈ 8 s) | `evidence/e0_tokenizer_summary.json` |
| E1–E3 – môi trường, load 8B 4-bit, LoRA, sinh GSM8K | Kaggle T4 | `notebooks/poc_gpu_llada.ipynb` | Kaggle: GPU T4 x2, Internet On; sửa ô `CONFIG`; Run All; tải `poc_results.zip` | `evidence/run_20261211T0053Z/` |
| E4 – bước cập nhật diffu-GRPO thật | Kaggle T4 | `notebooks/poc_gpu_e4.ipynb` (nhúng sẵn `patches/d1_kaggle_t4.patch` và `scripts/e4_train_step.py`) | Như trên; tải `poc_e4_results.zip` | `evidence/e4_summary.json` (sau khi chạy) |

Chuẩn bị cho E0:
- `.venv` với `huggingface_hub`, `tokenizers` (xem `requirements.txt`); không cần torch.
- Đặt zip dữ liệu giữa kỳ vào `data/raw/midterm/CV11_Data_batchD_v4.zip` (thư mục `data/` không được commit).
- Test: `.venv/Scripts/python.exe -m unittest discover tests`.

Lưu ý khi chạy Kaggle:
- Không dán token Hugging Face hay W&B vào notebook (model và dữ liệu đều công khai).
- Phiên hỏi "Are you still there?" sau khoảng 40 phút không thao tác: bấm "Continue editing".
- **Dừng phiên là mất `/kaggle/working`**: tải file zip kết quả trước khi bấm Stop session.

`patches/d1_kaggle_t4.patch` (áp trên d1 `faf85d6`): dtype theo cờ `--fp16` thay cho bf16 ghi cứng; tùy chọn `logps_chunk_size` chia nhỏ lượt forward tính log-prob; `set_seed(int(seed))` để chạy được trên Python ≥ 3.11. Kiểm tra: `git apply --check poc/patches/d1_kaggle_t4.patch` trong thư mục d1.

`results/` là chỗ để kết quả đầy đủ khi chạy local, không được commit.

## GĐ1 Evaluation PoC

This PoC checks a small numeric-answer evaluation path for reasoning generations. It does not load a model, download data, train, or run generated code.

From the repository root, run:

```powershell
python -m unittest poc.test_evaluate_math -v
python poc/evaluate_math.py poc/fixtures/related_work_eval_smoke.jsonl --output poc/results/related_work_eval_smoke.json
```

Input is JSONL with `id`, `reference`, and `prediction` string fields. References can use the GSM8K `####` marker; predictions may use that marker, `\\boxed{...}`, an explicit answer label, or a final standalone number. The evaluator reports numeric exact-match accuracy and prediction parse rate. It intentionally does not claim symbolic equivalence or support nonnumeric tasks.

`fixtures/related_work_eval_smoke.jsonl` contains synthetic examples only. `results/related_work_eval_smoke.json` is a parser/scoring smoke-test artifact, not a model result or benchmark result.
