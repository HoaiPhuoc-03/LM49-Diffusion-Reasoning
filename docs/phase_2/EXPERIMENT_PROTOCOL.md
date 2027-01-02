# Giao thức thực nghiệm Giai đoạn 2 (EXPERIMENT_PROTOCOL)

- **Chủ trì tổng hợp**: Phước (Integrator / Trainer)
- **Nhánh tích hợp**: `phuoc/feature/main-tmp` *(đổi tên từ `phuoc/feature/e5-integration`, mã nguồn đã kiểm định tại `427df58`)*
- **Ngày cập nhật**: 21/12/2026
- **Mục đích**: Tổng hợp biên bản E5, Resume và Smoke `K = 8, microbatch_size = 2`, đồng thời **khóa cố định** quy mô dữ liệu, siêu tham số, ngân sách GPU, tiêu chí kiểm tra 5–10 đề đầu và quy trình đánh giá trước khi merge vào `main` để chạy 2 lượt huấn luyện chính thức (`Sampled PKL` vs `Adapted Diffu-GRPO`).

Quy ước nhãn dữ liệu (nhất quán với [`E5_AND_RUNTIME.md`](./E5_AND_RUNTIME.md)):
- **[Đo]**: Số liệu đọc trực tiếp từ log/JSON thực nghiệm trên Kaggle GPU T4.
- **[Suy ra]**: Số liệu tính toán từ số đo kèm giả định rõ ràng.

---

## 1. Tổng hợp biên bản E5, Resume và Smoke `K = 8, microbatch_size = 2`

### 1.1. Bốn lượt kiểm định thực tế trên Kaggle GPU T4 × 2

| Lượt kiểm định | Người chạy | Thời gian (UTC) | Code / Notebook | Kết quả | Bằng chứng Drive / Kaggle |
|---|---|---|---|---|---|
| 1. Runtime check | Thi | 2026-12-20 07:09 | `thi/feature/llada-runtime` @ `e2c9952`, [`notebooks/verification/verify_runtime_t4.ipynb`](../../notebooks/verification/verify_runtime_t4.ipynb) | **Đạt 5/5 bước** (tái lập E3 trùng 3/3 văn bản, sửa bug `inference_mode`, kiểm định Gumbel float64) | `large_outputs/phase2_e5_runtime_thi/1_runtime_check_20261220T070912Z` |
| 2. E5 gốc (`K = 1`) | Thi | 2026-12-20 11:22 | `phuoc/feature/e5-integration` @ `b503913`, [`notebooks/verification/verify_e5_and_resume.ipynb`](../../notebooks/verification/verify_e5_and_resume.ipynb) | **Đạt mục 5 Master Design ở cả 2 nhánh** (10 prompt `dev/0..dev/9`, `seed = 42`) | `large_outputs/phase2_e5_runtime_thi/2_e5_20261220T112248Z` |
| 3. Save / Resume | Thi | 2026-12-20 12:53 | `b503913`, cắt sau prompt 7/9 (`Sampled PKL`) | **Đạt** (văn bản & reward khớp 100%, bước AdamW prompt 8 khớp tham chiếu trong 0,1%) | `large_outputs/phase2_e5_runtime_thi/3_resume_20261220T125358Z` |
| 4. Smoke bản vá (`K = 8, mb = 2`, `scale = 32768`) | Phước | 2026-12-21 03:57 | `phuoc/feature/e5-integration` @ `427df58`, [`notebooks/verification/verify_k8_microbatch.ipynb`](../../notebooks/verification/verify_k8_microbatch.ipynb) | **Đạt 100% ở cả 2 nhánh** (15m 48s, `skipped_by_scaler = 0`, VRAM 9,643 / 9,870 GiB) | [Drive `phase2_k8_smoke_phuoc`](https://drive.google.com/drive/folders/1jTPcYfMFJnFMNTB0oYN3p7pXnnF4nmb1) · [Kaggle Version #1](https://www.kaggle.com/code/hoaiphuoc03/lm49-phase2-k8-smoke) |

### 1.2. Đối chiếu trực tiếp trước và sau bản vá (`dev/0..dev/9`, `seed = 42`) [Đo]

| Chỉ số | Thi E5 (`Sampled PKL, K=1`) | **Phước Smoke (`Sampled PKL, K=8, mb=2`)** | Thi E5 (`Mean-field, scale=65536`) | **Phước Smoke (`Mean-field, scale=32768`)** |
|---|---:|---:|---:|---:|
| Đạt tiêu chí E5 (Master Design §5) | Đạt | **Đạt** | Đạt | **Đạt** |
| Peak VRAM (GiB trên 14,56 GiB T4) | 9,64 | **9,643** *(+0,003 GiB)* | 9,87 | **9,870** |
| Thời gian trung bình / prompt | 74,5 s | **70,2 s** | 70,3 s | **72,9 s** |
| Nhóm có tín hiệu / Real updates | 2/10 · 4/4 | **2/10 · 4/4** | 3/10 · 5/6 | **2/10 · 4/4** |
| Bước bị GradScaler bỏ qua (NaN) | 0 | **0** | 1 (prompt 8, `μ=0`) | **0** |
| `grad_norm_before_clip` | `1,67e-5 – 4,76e-3` | **`2,86e-3 – 3,64e-1`** *(tăng ~76×)* | `2,78 – 4,46` | **`3,03 – 5,10`** |
| `old_logp_mean` | *(chưa log)* | **`-0,0388` đến `-0,00018`** | *(chưa log)* | **`-3,58` đến `-2,56`** |
| Độ lệch `mean_ratio` tại `μ = 0` | `0,0` | **`0,0`** | `0,0` | **`0,0`** |
| Khớp vị trí `scored_positions` qua `μ` | *(chỉ kiểm số lượng)* | **`true`** *(khớp từng vị trí, `16` vị trí)* | *(chỉ kiểm số lượng)* | **`true`** *(khớp `247/252` vị trí)* |
| Khớp lịch LR (`warmup_steps = 2`) | *(warmup = 0)* | **`1,5e-6` → `3,0e-6`** | *(warmup = 0)* | **`1,5e-6` → `3,0e-6`** |

### 1.3. Năm kết luận kỹ thuật & khoa học đã được xác minh trước khi train chính

1. **Chunked microbatch gradient accumulation giữ trần VRAM khi `K = 8`**: Commit `05bc40e` (`_run_chunked_microbatch_backward()` trong [`src/lm49/training/trainer.py`](../../src/lm49/training/trainer.py)) thực hiện forward + `.backward()` từng chunk `microbatch_size = 2` với trọng số chính xác $w_e = \frac{1}{B_{\text{valid}} \cdot n_{c_e}}$ và giải phóng đồ thị tính toán trước khi sang chunk kế tiếp. Kết quả đo thật: tăng `K = 1 → 8` chỉ tăng Peak VRAM đúng **0,003 GiB** (`9,640 → 9,643 GiB`), đồng thời unit test CPU ([`tests/test_phuoc_trainer.py`](../../tests/test_phuoc_trainer.py)) chứng minh gradient và trọng số khớp full-batch trong sai số `1e-6`.
2. **Vì sao bắt buộc chọn `K = 8` thay vì `K = 1` cho `Sampled PKL` (insight cho bài báo ACL)**: Khi che 1 token mà giữ nguyên toàn bộ ngữ cảnh xung quanh, LLaDA-8B-Instruct dự đoán rất chắc chắn trên phần lớn token (`old_logp_mean = -0,00018` ở prompt 8 → xác suất $\approx 99{,}98\%$, kéo theo $\|\nabla \log p\| \approx 0$). Với `K = 1`, xác suất lấy trúng vị trí bất định rất thấp (`grad_norm` chỉ `1,67e-5 – 4,76e-3`). Tăng lên `K = 8` tăng khả năng chạm các token bất định (prompt 6: `old_logp_min = -0,477`, `grad_norm` tăng ~76× lên `0,364`, `ratio` ở `μ = 1` dịch chuyển rõ `0,999624`), trong khi chi phí thời gian cập nhật chỉ thêm ~5,9 s/prompt trung bình.
3. **Hạ `grad_scaler_init_scale` xuống `32768.0` loại bỏ bước NaN tràn fp16**: Ở E5 của Thi (`65536.0`), nhánh `Mean-field` bị GradScaler bỏ qua 1 bước ở prompt 8 (`μ = 0`). Sau khi hạ về `32768.0` trong [`configs/train.yaml`](../../configs/train.yaml), cả 2 nhánh đạt `skipped_by_scaler = 0` (4/4 bước cập nhật sạch, `scale_after` giữ nguyên `32768.0`).
4. **Tắt hoàn toàn 2 ngưỡng dừng sớm trong `configs/train.yaml`**: Vì tỉ lệ nhóm có tín hiệu ở `G = 2` đo được quanh `20–30%`, xác suất gặp chuỗi 10 prompt liên tiếp đồng nhất reward là rất cao (ước tính > 50% trong 480 prompt). Đặt `stop_after_consecutive_no_signal: null` và `stop_after_consecutive_no_real_update: null` tránh cắt nhầm lượt chạy chính.
5. **Hoàn thiện kiểm định CPU cho các mục chưa phủ trên GPU**: Commit `427df58` bổ sung unit test CPU xác minh khôi phục trạng thái `GradScaler` sau overflow skip, khôi phục `LambdaLR` giữa giai đoạn warmup ([`tests/test_phuoc_checkpoint.py`](../../tests/test_phuoc_checkpoint.py)), và log trực tiếp `scored_positions` + `old_logp_values` vào `metrics.jsonl` (74/74 unit tests PASS).

---

## 2. Giao thức huấn luyện chính thức (KHÓA — Không đổi giữa chừng)

Mọi cấu hình dưới đây đã được chốt nguyên bản trong [`configs/train.yaml`](../../configs/train.yaml) và [`configs/model.yaml`](../../configs/model.yaml). **Biến độc lập duy nhất giữa 2 lượt huấn luyện chính là `--estimator`** (`sampled_pkl` vs `mean_field`).

### 2.1. Model cơ sở, lượng tử hóa & LoRA

| Tham số | Giá trị khóa | Nguồn |
|---|---|---|
| Base model | `GSAI-ML/LLaDA-8B-Instruct` | [`configs/model.yaml`](../../configs/model.yaml) |
| Model revision (commit SHA) | `08b83a6feb34df1a6011b80c3c00c7563e963b07` | [`configs/model.yaml`](../../configs/model.yaml) |
| Quantization / Compute dtype | BitsAndBytes NF4 4-bit (double quant) / `float16` | [`configs/model.yaml`](../../configs/model.yaml) |
| LoRA rank / alpha / targets | `r = 32`, `alpha = 64`, `[q_proj, k_proj, v_proj, up_proj]` (`41.943.040` tham số fp32) | [`configs/model.yaml`](../../configs/model.yaml) |
| LoRA dropout | **`0.0`** (`model.lora_dropout_override: 0.0`) | [`configs/train.yaml`](../../configs/train.yaml) |
| Special tokens | `bos=126080`, `eos=pad=126081`, `eot=126348`, `mask=126336` | [`configs/model.yaml`](../../configs/model.yaml) |

### 2.2. Dữ liệu huấn luyện & kiểm chứng toàn vẹn (SHA-256)

- **Nguồn gốc**: GSM8K chính thức, chuẩn bị bằng [`scripts/prepare_data.py`](../../scripts/prepare_data.py) của Kiệt, loại toàn bộ 20 câu dev E3 khỏi tập train. Hai tham chiếu nguồn — GitHub `openai/grade-school-math` @ `3101c7d5072418e28b9008a6636bde82a006892c` (dùng trong notebook của Thi/Phước) và Hugging Face `openai/gsm8k` @ `e53f048856ff4f594e959d75785d2c2d37b678ee` (ghi trong `manifest.json` trên Drive của Kiệt và `METHOD_CHECKS.md` của Phong) — **trùng khớp nội dung 100% tới từng byte** (cùng mã SHA-256 ở cả 3 tập).
- **Vị trí dùng chung trên Drive**: [`datasets/gsm8k-main-prepared/`](https://drive.google.com/drive/folders/1gNklV18ARsl3K8BosRn9cPxS9i7dNEG7).
- **SHA-256 bắt buộc khớp trước khi chạy**:
  - `train.jsonl` (7.453 mẫu): `8c14a7cafa413a23f4abec8f29d2be0225218792b7b32c1a00502b20e9384496`
  - `dev.jsonl` (20 mẫu E3): `8d5c4a45696ca8b9fb7f3a9f87a9eee1d1192b3052001d1540813a6e634f0f70`
  - `test.jsonl` (1.319 mẫu): `2f49381fa533cbe07e321e40431def85636385133cc7284a9f8c2226b2747c2a`
  - `test_200_seed42.jsonl` (200 mẫu test cố định): `0420bfb8f1068b8d94e6e0e90781098098a8e7dff01d07a80259b68816945cff`
- **Quy mô & thứ tự train**: `data.max_prompts: 480`, `data.shuffle_seed: 42`, `data.max_prompt_length: 200`, `data.overlong_policy: warn`. Cả 2 nhánh dùng **cùng 480 prompt và cùng thứ tự** (`prompt_order_sha256` ghi trong `summary.json`).

### 2.3. Siêu tham số sinh rollout, ước lượng, tối ưu & checkpoint ([`configs/train.yaml`](../../configs/train.yaml))

| Nhóm | Tham số | Giá trị khóa | Ghi chú |
|---|---|---|---|
| **Run** | `seed` | `42` | Cố định cho cả 2 nhánh |
| **Rollout** | `group_size` ($G$) | `2` | Sinh tuần tự `generation_batch_size: 1` |
| **Rollout** | `gen_length` / `steps` / `block_length` | `128` / `64` / `32` | Khớp cấu hình `train` của `model.yaml` |
| **Rollout** | `temperature` / `remasking` | `0.9` / `low_confidence` | Nhiễu Gumbel tính bằng `float64` |
| **Estimator** | `num_positions` ($K$) | **`8`** | Áp dụng cho `sampled_pkl`; `mean_field` chấm toàn bộ token nội dung |
| **Estimator** | `microbatch_size` | **`2`** | Kích hoạt chunked backward cho `sampled_pkl` (peak VRAM ~9,64 GiB) |
| **Estimator** | `p_mask_prompt` | `0.0` | Không che prompt ở cả 2 nhánh; chỉ chấm token nội dung (loại EOS/EOT) |
| **Loss / PPO** | `mu_iterations` ($\mu$) | `2` | Giữ cố định lời giải, reward, advantage, vị trí, target, `old_logp` |
| **Loss / PPO** | `clip_eps` ($\epsilon$) / `max_log_ratio` | `0.2` / `20.0` | Trung bình 2 tầng: completion-level rồi batch-level |
| **Advantage** | `advantage_ddof` / `advantage_eps` | `0` / `1.0e-4` | Nhóm đồng nhất reward nhận advantage = 0 và bỏ qua (`skip_uniform_reward: true`) |
| **Optimizer** | Optimizer / `lr` / `weight_decay` | `AdamW` / **`3.0e-6`** / `0.0` | PyTorch default $\beta_1=0{,}9, \beta_2=0{,}999$ |
| **Schedule** | `lr_schedule` / `warmup_steps` | `constant_with_warmup` / **`2`** | Bước cập nhật 1 dùng `1,5e-6`, từ bước 2 dùng `3,0e-6` |
| **Stability** | `kl_coef` / `max_grad_norm` | `0.0` / `1.0` | Không cần reference model trên T4 |
| **AMP** | `use_amp_fp16` / `grad_scaler_init_scale` | `true` / **`32768.0`** | Tránh bước NaN tràn fp16 đầu lượt |
| **Checkpoint** | `save_every_prompts` / `save_every_minutes` | **`20`** / `30.0` | Lưu atomic + `latest.json` khoảng mỗi ~24 phút |
| **Early stop** | `stop_after_consecutive_no_signal` / `no_real_update` | `null` / `null` | Tắt hoàn toàn |

### 2.4. Bộ chấm thưởng & khác biệt có chủ đích so với `d1` gốc

- **Bộ chấm thưởng**: Giữ nguyên bộ chấm chặt GĐ1 ([`src/lm49/training/rewards.py`](../../src/lm49/training/rewards.py) → [`src/lm49/evaluation/math_answers.py`](../../src/lm49/evaluation/math_answers.py)), phần thưởng nhị phân `{0, 1}` (đúng/sai sau chuẩn hóa số học chặt; parse error / conflict nhận `0`). Không nới bộ chấm giữa chừng để bảo toàn tính nhất quán giữa train reward và test evaluator.
- **Tuyên bố phạm vi cho bài báo**: Nhánh baseline được gọi chính xác là **Adapted Diffu-GRPO (Mean-field)** chứ không phải tái lập nguyên xi `d1` trên A100 — do khác biệt có kiểm soát về phần cứng và công bằng giữa 2 nhánh (`G=2`, `μ=2`, `gen_length=128`, `LoRA r=32`, `p_mask_prompt=0.0`, loại EOS khỏi mask, reward nhị phân 0/1, `KL=0`, `fp16 + GradScaler` trên T4). Bảng đối chiếu chi tiết giữ nguyên theo [Mục 2.4 của `E5_AND_RUNTIME.md`](./E5_AND_RUNTIME.md#24-khác-biệt-giữa-adapted-diffu-grpo-và-d1-gốc).

---

## 3. Giao thức đánh giá chính thức (Kiệt – Task C)

### 3.1. Tập test cố định (`T = 200` câu)

- **Lý do chọn `T = 200` thay vì toàn bộ 1.319 câu** [Suy ra]:
  - Tốc độ sinh đánh giá chuẩn E3 (`gen_length = 256, steps = 128, temperature = 0.0`) đo được là ~75–91 s/câu ([`E5_AND_RUNTIME.md` §3](./E5_AND_RUNTIME.md#3-runtime-check-phần-a-của-thi-đo)).
  - Chạy đủ 1.319 câu cho 1 checkpoint tốn ~33 giờ GPU (~99 giờ cho 3 mô hình), vượt quá ngân sách và mốc hạn 24/12.
  - Chọn **200 câu cố định** trích ngẫu nhiên tất định (`seed = 42`) từ `test.jsonl` (1.319 câu):
    - Thời gian đánh giá: ~4,2–5,0 giờ GPU / checkpoint (chạy song song 2 checkpoint trên Kaggle T4 × 2 chỉ mất ~4,5–5 giờ wall-clock).
    - Độ rộng bán khoảng tin cậy Wilson 95% quanh mức accuracy ~70% là ±6,2% — đủ ý nghĩa thống kê cho ACL Short Paper kết hợp kiểm định ghép cặp McNemar exact test trên cùng 200 ID.
- **Khóa danh sách 200 câu test**:
  - Tập con cố định **`test_200_seed42.jsonl`** (200 câu, trích tất định từ `test.jsonl` 1.319 câu bằng `random.Random(42).sample(rows, 200)`, sắp xếp tăng dần theo `source_index`, ID từ `main/test/1` tới `main/test/1316`, đã kiểm tra 200/200 gold reference hợp lệ với bộ chấm chung).
  - **Vị trí lưu chung trên Drive**: [`datasets/gsm8k-main-prepared/`](https://drive.google.com/drive/folders/1gNklV18ARsl3K8BosRn9cPxS9i7dNEG7) → `test_200_seed42.jsonl` (`197.239` bytes).
  - **SHA-256 bắt buộc khớp**: `0420bfb8f1068b8d94e6e0e90781098098a8e7dff01d07a80259b68816945cff`.
  - **Không thay đổi tập 200 câu** sau khi đã xem kết quả bất kỳ mô hình nào.

### 3.2. Ba mô hình đánh giá & chỉ số bắt buộc

Đánh giá đúng 3 cấu hình trên cùng 200 câu test, cùng thiết lập sinh E3 (`gen_length = 256`, `steps = 128`, `block_length = 32`, `temperature = 0.0`, `remasking = low_confidence`) bằng [`scripts/generate_evaluation.py`](../../scripts/generate_evaluation.py) và [`scripts/compare_runs.py`](../../scripts/compare_runs.py):

1. **`Base`**: `GSAI-ML/LLaDA-8B-Instruct` nguyên bản (không gắn LoRA).
2. **`Sampled PKL`**: Checkpoint cuối (sau 480 prompt) của nhánh `--estimator sampled_pkl` (`K = 8`).
3. **`Adapted Diffu-GRPO`**: Checkpoint cuối (sau 480 prompt) của nhánh `--estimator mean_field`.

> **Quy tắc provenance & đường dẫn adapter bắt buộc cho `scripts/generate_evaluation.py` & `scripts/compare_runs.py`**:
> 1. **Không tách file `test_200_seed42.jsonl` thành nhiều mảnh (ví dụ 100 + 100 câu)**: `generate_evaluation.py` băm toàn bộ file `--data` vào `dataset_sha256` và `compare_runs.py` từ chối mọi lượt trộn hoặc lệch `dataset_sha256`. Mỗi mô hình bắt buộc chạy trọn nguyên file `test_200_seed42.jsonl` trên 1 GPU (~4,2–5,0 giờ/mô hình, gọn trong phiên 12h).
> 2. **Luôn truyền `--device 0`** cho mọi tiến trình và tách GPU bằng biến môi trường `CUDA_VISIBLE_DEVICES=0` / `CUDA_VISIBLE_DEVICES=1` (vì `device` nằm trong metadata đối chiếu của `compare_runs.py`).
> 3. **Không truyền `--max-prompt-tokens`** (giữ mặc định `None`) để không từ chối câu test dài >200 token.
> 4. **Đường dẫn bàn giao adapter cuối**: Với `max_prompts = 480` và `save_every_prompts = 20` (`480 % 20 == 0`), `RLTrainer` lưu checkpoint cuối tại `<run_dir>/checkpoints/step_0480/` (không tạo thư mục `final/`), và các file trọng số PEFT (`adapter_config.json`, `adapter_model.safetensors`, `meta.json`) nằm trong thư mục con **`checkpoints/step_0480/adapter/`**. Phong & Thi tải đúng thư mục `adapter/` này lên Drive `checkpoints/<run_id>/adapter/`, và Kiệt truyền trực tiếp đường dẫn chứa `adapter_config.json` đó vào cờ `--adapter`.

Các chỉ số bắt buộc trong báo cáo (`RESULTS_AND_ANALYSIS.md`):
- Accuracy (`exact_match`), Wilson 95% CI, Parse rate (`ok / 200`) và phân rã trạng thái (`ok`, `parse_error`, `invalid`, `conflict`).
- So sánh ghép cặp: Kiệt chạy `scripts/compare_runs.py` 2 lần (`--baseline Base` và `--baseline Adapted-Diffu-GRPO`, kèm `--expected-ids test_200_seed42.jsonl`) để xuất đủ bảng chéo 2×2 (`both_correct`, `both_incorrect`, `corrected`, `regressed`, `delta_percentage_points`) cho cả 3 cặp (`Sampled PKL` vs `Base`, `Adapted Diffu-GRPO` vs `Base`, `Sampled PKL` vs `Adapted Diffu-GRPO`). Từ file `comparison.json` đó, Phước tính **Wilson 95% CI**, **McNemar exact test ($p$-value)** và **paired bootstrap 95% CI** bằng script CPU khi tổng hợp `RESULTS_AND_ANALYSIS.md`.
- Phân tích định tính ít nhất 3–5 ví dụ đổi từ sai → đúng và đúng → sai.
- **Phạm vi tiếng Việt**: Không dùng dữ liệu `CV11` từ bài giữa kỳ (khác bài toán và phân phối). Thí nghiệm chính giữ nguyên GSM8K tiếng Anh chuẩn PADRE; chỉ cân nhắc bổ sung bảng phụ zero-shot tiếng Việt (20–30 câu toán sạch) nếu còn dư quota GPU và thời gian sau khi hoàn tất 100% đánh giá chính.

---

## 4. Phân bổ ngân sách GPU & Kế hoạch chạy (Kaggle T4 × 2)

### 4.1. Cơ chế tính quota Kaggle đã xác minh [Đo]

- Cả lượt E5 của Thi (21,5 phút chạy song song 2 GPU → quota tăng 22 phút) và lượt Smoke `K = 8` của Phước (15 phút 48 giây chạy song song 2 GPU → quota tăng từ `00:00` lên `00:15 / 30 hrs`) đều xác nhận: **Kaggle tính quota theo thời gian phiên (wall-clock), không nhân đôi khi dùng `GPU T4 x2`**.
- Giới hạn mỗi phiên Kaggle: **tối đa 12 giờ liên tục**; hạn mức tuần: **30 giờ / tài khoản**.

### 4.2. Dự toán chi phí GPU thực tế [Suy ra từ tốc độ đo `70,2–72,9 s/prompt` và `75–91 s/câu eval`]

| Hạng mục | Cấu hình chạy trên Kaggle T4 × 2 | Dự toán wall-clock | Số phiên 12h | Phụ trách chạy |
|---|---|---:|---:|---|
| **1. Train chính 2 nhánh song song (480 prompt/nhánh)** | GPU 0: `sampled_pkl` (`K=8, mb=2`) · GPU 1: `mean_field` (`scale=32768`) | **9,5 – 10,5 giờ** | 1 phiên *(có resume nếu bị ngắt)* | Phong & Thi (hoặc chạy chung 1 phiên T4×2) |
| **2. Eval `Base` + `Sampled PKL` (200 câu test)** | GPU 0: `Base` (đủ 200 câu) · GPU 1: `Sampled PKL` (đủ 200 câu, song song; đều dùng `--device 0`) | **4,2 – 5,0 giờ** | 1 phiên | Kiệt |
| **3. Eval `Adapted Diffu-GRPO` (200 câu test)** | 1 GPU: `Adapted Diffu-GRPO` chạy trọn file `test_200_seed42.jsonl` *(không tách 100+100 để khớp `dataset_sha256`)* | **4,2 – 5,0 giờ** | 1 phiên | Kiệt |
| **4. Dự phòng (resume / lỗi mạng / kiểm tra 5–10 đề đầu)** | — | **~3 – 4 giờ** | — | Cả nhóm |
| **Tổng ngân sách dự kiến** | — | **~21 – 24,5 giờ wall-clock** | **3 phiên** | Dư thoải mái trong quỹ 30h/tuần/tài khoản |

> **Lưu ý an toàn khi chạy phiên 10 giờ**:
> - Với `save_every_prompts: 20`, checkpoint mới được ghi sau mỗi ~24 phút vào `checkpoints/step_XXXX/` và cập nhật `checkpoints/latest.json`.
> - Nếu tốc độ phiên Kaggle chậm hơn mức trung bình (ví dụ >82 s/prompt làm tổng thời gian tiến sát 11,5 giờ), phải tách thành 2 phiên (ví dụ 240 + 240 prompt) và nối tiếp bằng `--resume <run_dir>/checkpoints/latest.json`, sao lưu checkpoint lên Kaggle Dataset hoặc Drive giữa 2 phiên.

---

## 5. Quy trình kiểm tra 5–10 đề đầu (Nhiệm vụ 4) & Điều kiện dừng khẩn cấp

### 5.1. Lệnh chạy chuẩn dùng chung (bắt buộc dùng `scripts/train.py` + `configs/train.yaml`)

> **Lưu ý thống nhất nhánh `Sampled PKL`**: Cả 2 lượt huấn luyện chính bắt buộc dùng [`scripts/train.py`](../../scripts/train.py) và [`configs/train.yaml`](../../configs/train.yaml) (`K = 8, microbatch_size = 2, grad_scaler_init_scale = 32768.0`, prompt chuẩn E3 của Kiệt). Không dùng `scripts/train_sampled_pkl.py` hay `configs/sampled_pkl.yaml` (`K = 4`, chỉ dùng cho kiểm thử CPU Task B). Checkpoint cuối sau 480 prompt nằm tại `<OUTPUT_DIR>/<run_id>/checkpoints/step_0480/adapter/`.

```bash
# GPU 0 — Nhánh Sampled PKL (K = 8, microbatch_size = 2)
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python3 scripts/train.py \
  --config configs/train.yaml \
  --estimator sampled_pkl \
  --train-jsonl <PATH_TO_PREPARED>/train.jsonl \
  --seed 42 \
  --run-id 20261221_train_sampled_pkl_k8_n480_s42 \
  --output-dir <OUTPUT_DIR>

# GPU 1 — Nhánh Adapted Diffu-GRPO (Mean-field, grad_scaler_init_scale = 32768)
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src python3 scripts/train.py \
  --config configs/train.yaml \
  --estimator mean_field \
  --train-jsonl <PATH_TO_PREPARED>/train.jsonl \
  --seed 42 \
  --run-id 20261221_train_mean_field_n480_s42 \
  --output-dir <OUTPUT_DIR>
```

### 5.2. Checklist soi 5–10 đề đầu trước khi thả chạy đủ 480 đề

Phước, Phong và Thi cùng rà `metrics.jsonl` và `rollouts.jsonl` của 5–10 prompt đầu trên cả 2 nhánh:

- [ ] `resolved_config.json` của 2 nhánh **chỉ khác nhau duy nhất `estimator.name`**, cùng `prompt_order_sha256` (sau khi kết thúc / từ log prompt đầu), `max_prompts = 480`, `seed = 42`, `lora_dropout_override = 0.0`, `grad_scaler_init_scale = 32768.0`.
- [ ] Peak VRAM ổn định quanh `9,6–10,5 GiB`, không tăng dần theo số prompt (không rò rỉ bộ nhớ).
- [ ] Tốc độ ổn định trong `60–85 s/prompt`.
- [ ] Tại mọi bước có tín hiệu đầu tiên: `mu_index = 0` có `mean_ratio = 1.0 ± 1e-3`, `scored_positions` khớp tuyệt đối giữa `mu = 0` và `mu = 1`, `loss` hữu hạn, `grad_norm_before_clip > 0` hữu hạn, `is_real_update = true`, `num_changed_tensors ∈ {128, 256}`.
- [ ] Không có lỗi parse hệ thống ở `rollouts.jsonl` (tỉ lệ `ok` trên rollout bình thường quanh ~80–95%).

### 5.3. Điều kiện dừng khẩn cấp & nguyên tắc trung thực thực nghiệm

- **Dừng ngay để sửa** nếu xảy ra một trong các dấu hiệu: (1) OOM / crash tiến trình; (2) `nonfinite_loss` hoặc `optimizer_skipped_by_scaler = true` xảy ra **≥ 3 bước có tín hiệu liên tiếp**; (3) **0 nhóm có tín hiệu sau 30 prompt đầu**; (4) tốc độ tụt xuống **> 120 s/prompt** kéo dài.
- **Không cherry-pick seed**: Do GPU training không tất định tuyệt đối từng bit (chênh `grad_norm` ~2,8% giữa 2 lượt cùng seed theo [`E5_AND_RUNTIME.md` §5.2](./E5_AND_RUNTIME.md#52-lần-2-20261220t125358z-sampled-pkl-9-prompt-cắt-sau-prompt-7-đo)), mỗi nhánh chỉ chạy **1 lượt chính thức duy nhất** theo giao thức đã khóa và báo cáo nguyên trạng kết quả (kể cả nếu chênh lệch giữa 2 phương pháp không đạt ý nghĩa thống kê).

---

## 6. Trạng thái xác nhận trước khi merge `main`

| Thành viên | Hạng mục xác nhận | Trạng thái | Ghi chú / Mã kiểm chứng |
|---|---|---|---|
| **Phước** | Code tích hợp, microbatch backward `K = 8`, test CPU 82/82 sau merge đủ 4 nhánh, smoke Kaggle `K = 8` PASS, chốt giao thức | **Đã hoàn tất** | Nhánh `phuoc/feature/main-tmp`, [Kaggle v1](https://www.kaggle.com/code/hoaiphuoc03/lm49-phase2-k8-smoke) |
| **Thi** | Runtime check 5/5, E5 `K = 1` & Resume trên T4, đo chi phí thực tế | **Đã hoàn tất** | Nhánh `thi/feature/llada-runtime` (`5734cdc`), [`E5_AND_RUNTIME.md`](./E5_AND_RUNTIME.md) |
| **Phong** | Kiểm chứng công thức, phân tích E5 `K = 1`, bổ sung `summarize_token_scores` & `accumulate_policy_loss_microbatched`, Method Notes ACL | **Đã hoàn tất Task B** *(đã merge)* | Nhánh `phong/feature/token-estimators` (`55a164e`), [`METHOD_CHECKS.md`](./METHOD_CHECKS.md) *(lưu ý Task C chạy `K = 8` theo `configs/train.yaml`)* |
| **Kiệt** | Đọc thủ công 40/40 lời giải E5 (0 lệch), CLI sinh eval có resume (`generate_evaluation.py`) & `compare_runs.py --baseline` | **Đã hoàn tất Task B** *(đã merge)* | Nhánh `kiet/feature/evaluation-integration` (`f05170e`), [`KIET_E5_REVIEW.md`](./KIET_E5_REVIEW.md) · Đã khóa `test_200_seed42.jsonl` (`SHA-256: 0420bfb8...45cff`) trên Drive |
