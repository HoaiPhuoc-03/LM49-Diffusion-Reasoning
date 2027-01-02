# Train chính và chi phí của hai nhánh: mean-field và Sampled PKL

Người viết: Thi · Nhánh `thi/feature/llada-runtime` · Cập nhật 23/12/2026

Tài liệu ghi lại lượt train chính thức của nhánh Adapted Diffu-GRPO (mean-field, Thi chạy) và bảng chi phí của cả hai nhánh cho RQ3. Số của nhánh Sampled PKL (Phong chạy) do Thi tính từ log Phong đưa lên Drive, theo cùng định nghĩa với nhánh mean-field (mục 3.1). Đây mới là nửa chi phí của RQ3: phần chất lượng (accuracy so với chi phí) chờ kết quả eval của Kiệt.

Quy ước nhãn: **[Đo]** là số đọc thẳng từ file kết quả. **[Suy ra]** là số tính từ số đo, hoặc nhận định có ghi giả định. Seed 42. Thời gian ghi theo UTC (giờ Việt Nam = UTC + 7). MF là mean-field, PKL là Sampled PKL.

---

## 0. Tóm tắt

- **Cả hai nhánh train xong 480/480 prompt.** Cùng code `main` @ `a02d0d7`, cùng dữ liệu, thứ tự prompt và config; `resolved_config.json` chỉ khác `estimator.name` và các đường dẫn. [Đo]
- **Chi phí riêng của estimator khác nhau khoảng 8 lần.** Phần tối ưu mỗi nhóm có tín hiệu tốn 4,17 s (MF) và 34,28 s (PKL). Sinh lời giải chiếm 98,6% (MF) và 88,8% (PKL) thời gian train thuần, tức 9,59 h và 11,30 h (mục 3). [Đo]
- **Tín hiệu và bước cập nhật:** MF có 120 nhóm có tín hiệu (25,0%), 238 bước cập nhật thật, GradScaler bỏ qua 2 bước. PKL có 133 nhóm (27,7%), 266 bước, không bỏ bước nào. [Đo]
- **Hai nhánh không dùng chung khởi tạo LoRA** (mục 4.6). Ma trận A của hai adapter khác nhau hoàn toàn dù cùng seed 42, vì đường train LLaDA thật trong `scripts/train.py` không đặt seed torch trước khi tạo LoRA. Chênh lệch giữa hai nhánh vì vậy gồm cả phần ngẫu nhiên của khởi tạo. [Đo; nguyên nhân: Suy ra từ code]
- **VRAM đỉnh 11,08 GiB (MF) và 10,85 GiB (PKL)**, cùng ở prompt 86 (218 token). Ngưỡng 10,5 GiB của protocol chỉ bị vượt ở prompt dài hơn 200 token (mục 3.3). [Đo]
- **Chạy tiếp từ checkpoint không làm lệch trạng thái train** ở cả hai nhánh (mục 4.5). [Đo]
- **Adapter của cả hai nhánh đổi trọng số rất ít.** Phần tử lớn nhất của ΔW chỉ khoảng 1,5e-4 (mục 4.4). [Đo]

## 1. Bản ghi run [Đo]

### 1.1. Mean-field (Thi)

| Mục | Giá trị |
|---|---|
| Run ID | `20261221_train_mean_field_n480_s42` |
| Code train | `main` @ `a02d0d774453095bb6d3fff26e21554bd5ea5ec5` (`scripts/train.py`, `configs/train.yaml`) |
| Notebook | [`notebooks/train_mean_field.ipynb`](../../notebooks/train_mean_field.ipynb), nhánh `thi/feature/llada-runtime` @ `3781be1` |
| Dữ liệu train | `train.jsonl` SHA-256 `8c14a7cafa413a23f4abec8f29d2be0225218792b7b32c1a00502b20e9384496`; 480 prompt, `shuffle_seed` 42 |
| Thứ tự prompt | `prompt_order_sha256` `b18bf270c89ac584621afcd73b27bb3b7ca276999a56a64dd11d9e7e277a90b6` |
| Config hiệu lực | SHA-256 `376c41b9680f04434b4b438f7f50959e816804b8dccc6dfc69b51d86a321e4b8`; `configs/model.yaml` SHA-256 `99be1e6b72fb77ac6d8ae994c6ffe6701dcbe201c36da9f786b646e488e7328a` |
| Model gốc | `GSAI-ML/LLaDA-8B-Instruct` revision `08b83a6feb34df1a6011b80c3c00c7563e963b07`, NF4 + LoRA (r 32, α 64, dropout 0, q/k/v/up); 41 943 040 tham số train |
| Adapter cuối | `adapter_model.safetensors` SHA-256 `4a96e39cb2741df7962e92f02c639d20f9f2eac851dbbb3e00f5283f03791cdf`; SHA-256 của cả 4 file nằm trong `HANDOFF.json` |
| Môi trường | Kaggle, Tesla T4; Python 3.13.16, torch 2.11.0+cu130, transformers 4.49.0, peft 0.15.1, bitsandbytes 0.50.2 |
| Drive | adapter: `checkpoints/20261221_train_mean_field_n480_s42/`; log hai phiên và README: `large_outputs/phase2_train_mean_field_thi/` |
| Kaggle | notebook `lm49-phase2-train`, mỗi phiên là một version. Toàn bộ output của hai phiên đã đưa lên Drive |

| Phiên | Thời gian (UTC) | Prompt | GPU | Lý do dừng | Mã thoát | Tiến trình train | Cài đặt trước train |
|---|---|---|---|---|---|---:|---:|
| Pilot `20261221T170954Z` | 21/12 17:09–17:37 | 0–19 | T4 số 0 | `pilot_checkpoint` (notebook dừng ở `step_0020`) | −15 | 1 610,2 s | 115,6 s |
| Chính `20261221T180744Z` | 21/12 18:06 – 22/12 03:21 | 20–479, chạy tiếp từ `step_0020` | T4 số 0 | `finished` | 0 | 33 132,3 s | 137,3 s |

### 1.2. Sampled PKL (Phong; Thi đọc từ log trên Drive)

| Mục | Giá trị |
|---|---|
| Run ID | `20261221_train_sampled_pkl_k8_n480_s42` |
| Code train | `main` @ `a02d0d7`, cùng `scripts/train.py` và `configs/train.yaml` (K = 8, microbatch 2) |
| Notebook | notebook riêng của Phong, không phải notebook ở mục 1.1. Log có `notebook_monitor.log` và `reload_verification_<run_id>.json` |
| Dữ liệu, thứ tự prompt, model gốc | giống nhánh mean-field: `train.jsonl` `8c14a7ca…`, `prompt_order_sha256` `b18bf270…`, revision `08b83a6f…`. 480 `completed_prompt_ids` trùng thứ tự với nhánh mean-field |
| Config | `resolved_config.json` khác nhánh mean-field ở `estimator.name` và các đường dẫn (`run_id`, `output_dir`, `resume_from`, `model_config_path`) |
| Adapter cuối | `step_0480`. `adapter_model.safetensors` SHA-256 `ee2c2585ed8a1a050367d27dfef32f30b4916cfe0c1bd426653afb22a08bae93`; SHA-256 của 4 file nằm trong `adapter_manifest.json` và khớp file trên Drive. Notebook của Phong nạp lại adapter sau khi train: đạt, logits hữu hạn |
| Drive | adapter: `checkpoints/final_adapter_20261221_train_sampled_pkl_k8_n480_s42/` (4 file adapter để thẳng trong thư mục, không có thư mục con `adapter/` như protocol mục 3.2; thư mục này truyền thẳng được vào `--adapter`); log: `large_outputs/phase2_train_sampled_pkl_phong/` |

| Phiên | Thời gian (UTC) | Prompt | Kết thúc |
|---|---|---|---|
| Phiên 1 (trước phiên cuối) | 21–22/12 (~11,05 h, theo [`METHOD_CHECKS.md`](./METHOD_CHECKS.md)) | 0–465; checkpoint cuối `step_0460` | Dừng sau `step_0460` |
| Cuối | 22/12 08:45–09:18 (0,55 h) | 460–479, chạy tiếp từ `step_0460` | Mã thoát 0 |

- Log trên Drive lưu đầy đủ `metrics.jsonl` và `rollouts.jsonl` cho toàn bộ 480 prompt, cùng `notebook_monitor.log` của cả 2 phiên (`11,05 h + 0,55 h = 11,60 h`, tổng hợp thêm trong [`METHOD_CHECKS.md`](./METHOD_CHECKS.md) và [`RESULTS_AND_ANALYSIS.md`](./RESULTS_AND_ANALYSIS.md)). Một số chỉ số phụ riêng của phiên 1 (thời gian cài đặt trước train, phần phụ nạp model và quota tuần Kaggle) không được ghi tách riêng trong log.
- `metrics.jsonl` có đúng một chỗ chỉ số prompt quay lui (465 → 460), nên có ít nhất 2 phiên.

### 1.3. Cấu hình chung

Cấu hình theo [`EXPERIMENT_PROTOCOL.md`](./EXPERIMENT_PROTOCOL.md) mục 2:
- G = 2 lời giải mỗi prompt; sinh 128 token, 64 bước, block 32, temperature 0,9;
- μ = 2, clip 0,2, lr 3e-6 (warmup 2 bước), `max_grad_norm` 1,0, KL 0, AMP fp16, `grad_scaler_init_scale` 32768.

## 2. Nguồn số liệu

**Mean-field.** Số liệu lấy từ log của notebook, gộp cả hai phiên:
- `metrics.jsonl`: 600 dòng. Mỗi prompt không có tín hiệu có 1 dòng; mỗi prompt có tín hiệu có 2 dòng, ứng với `μ = 0` và `μ = 1`.
- `rollouts.jsonl`, `sessions.jsonl`, `cost.md`.

**Sampled PKL.** Số liệu lấy từ `metrics.jsonl` và `rollouts.jsonl` trên Drive.
- `metrics.jsonl` có 622 dòng. Trong đó 9 dòng của prompt 460–465 thuộc phiên trước: phiên đó chạy quá checkpoint `step_0460` rồi dừng, nên phiên sau chạy lại 6 prompt này.
- Với mỗi cặp (prompt, μ), giữ dòng cuối cùng (của phiên sau, đúng với quỹ đạo dẫn tới adapter cuối). Còn 613 dòng, bằng 347 + 2 × 133.
- Thời gian của 9 dòng bị bỏ được ghi riêng thành "phần chạy lại".

**Adapter.** Cả hai `adapter_model.safetensors` được đọc bằng numpy, không nạp model.

Phần `timing` trong `summary.json` của mỗi nhánh chỉ tính phiên cuối, nên không dùng cho bảng chi phí.

## 3. Bảng chi phí

### 3.1. Định nghĩa cột (dùng chung cho hai nhánh)

- **Thời gian một pha:** tổng `phase_seconds[pha]` trên các dòng đã chọn ở mục 2.
- **Train thuần:** tổng thời gian của 6 pha.
- **Phần tối ưu mỗi nhóm có tín hiệu:** (`old_logp` + `current_logp` + `backward` + `optimizer`) chia cho số nhóm có tín hiệu.
- **Phần phụ:** thời gian tiến trình `scripts/train.py` trừ thời gian train thuần. Gồm nạp model, lưu checkpoint và nạp lại khi chạy tiếp.
- **VRAM:** lấy `phase_peak_vram_gib[pha]` (`torch.cuda.max_memory_allocated`) của từng dòng. Báo trung vị, p95 (numpy, nội suy tuyến tính) và giá trị lớn nhất.

### 3.2. Bảng [Đo]

| Nhóm | Mục | Mean-field | Sampled PKL (K = 8) |
|---|---|---:|---:|
| Lượng công việc | Prompt đã train | 480 | 480 |
| | Lời giải đã sinh | 960 | 960 |
| | Nhóm có tín hiệu | 120 (25,0%) | 133 (27,7%) |
| | Bước cập nhật thật | 238 | 266 |
| | Bước bị bỏ (`grad_scaler_skip` / `nonfinite_loss`) | 2 / 0 | 0 / 0 |
| Thời gian theo pha: tổng (số dòng; trung bình mỗi dòng) | `generate` | 34 031,3 s (480; 70,90 s) | 36 126,2 s (480; 75,26 s) |
| | `reward` | 0,3 s (480; 0,001 s) | 0,3 s (480; 0,001 s) |
| | `old_logp` | 94,6 s (120; 0,788 s) | 911,6 s (133; 6,854 s) |
| | `current_logp` | 190,9 s (240; 0,795 s) | 1 808,4 s (266; 6,798 s) |
| | `backward` | 210,4 s (240; 0,877 s) | 1 833,3 s (266; 6,892 s) |
| | `optimizer` | 5,0 s (240; 0,021 s) | 5,5 s (266; 0,021 s) |
| Thời gian tổng hợp | Train thuần | 34 532,5 s (9,59 h) | 40 685,4 s (11,30 h) |
| | Tỉ lệ `generate` | 98,6% | 88,8% |
| | Giây mỗi prompt | 71,9 s | 84,8 s |
| | **Phần tối ưu mỗi nhóm có tín hiệu** | **4,17 s** (500,9 s / 120) | **34,28 s** (4 558,8 s / 133) |
| | Phần chạy lại (prompt chạy hai lần do dừng sau checkpoint) | 0 s | 572,0 s |
| | Tiến trình train, mọi phiên | 34 742,5 s (9,65 h) | ≥ 11,46 h *(train thuần + chạy lại; phiên cuối ~31 phút)* |
| | Phần phụ | 210,0 s | Không tách riêng trong log phiên 1 |
| | Cài đặt trước train, mọi phiên (pip, tải code và dữ liệu) | 252,9 s | Không tách riêng trong log phiên 1 |
| VRAM, GiB (trung vị / p95 / lớn nhất) | `generate` | 6,70 / 6,71 / 6,72 | 6,69 / 6,70 / 6,72 |
| | `old_logp` | 6,33 / 6,35 / 6,37 | 6,32 / 6,35 / 6,38 |
| | `current_logp` | 9,92 / 10,49 / 11,08 | 9,69 / 10,29 / 10,85 |
| | `backward` | 9,75 / 10,29 / 10,87 | 9,69 / 10,29 / 10,85 |
| | `optimizer` | 6,28 / 6,29 / 6,29 | 6,28 / 6,29 / 6,29 |
| Tài nguyên | GPU-giờ của tiến trình train (1 × T4) | 9,65 | ≥ 11,46 *(train thuần 11,30 h + phần chạy lại 0,16 h)* |
| | Wall-clock notebook, cơ sở tính quota Kaggle (protocol mục 4.1) | 0,48 + 9,24 = 9,72 h | 11,05 + 0,55 = 11,60 h *(2 phiên)* |
| | Quota Kaggle đã dùng trong tuần | 1:14 trước pilot; 1:44 trước phiên chính; 10:59 sau phiên chính (còn 19:01 / 30 h) | Không ghi nhận riêng trong log |

### 3.3. Diễn giải [Suy ra]

- **Thời gian `generate` không phụ thuộc estimator.**
  - Hai nhánh sinh cùng số lời giải với cùng thiết lập (128 token, 64 bước), nên khối lượng tính của mỗi prompt là như nhau.
  - PKL chậm hơn 6% ở pha này (75,3 so với 70,9 s/prompt). Chênh lệch đó đến từ GPU hoặc phiên Kaggle: ở E5, cùng code mà tốc độ đã chênh 59–74 s/prompt ([`E5_AND_RUNTIME.md` mục 6.2](./E5_AND_RUNTIME.md#62-thời-gian-sinh-thay-đổi-theo-gpu-và-phiên-đo)).
- **Con số đúng để so hai estimator là phần tối ưu mỗi nhóm có tín hiệu: PKL tốn gấp 8,2 lần MF (34,28 s so với 4,17 s).**
  - Từng pha đều gấp khoảng 8 lần: `old_logp` 8,7 lần, `current_logp` 8,6 lần, `backward` 7,9 lần.
  - Điều này khớp với việc PKL chấm K = 8 vị trí, mỗi vị trí một lần forward riêng, trong khi mean-field chỉ cần một lần forward cho mỗi lời giải.
- **Trong tổng thời gian, PKL dài hơn MF 1,71 h.** Gồm 1,13 h do estimator (phần tối ưu) và 0,58 h do tốc độ sinh của phiên. Phần tối ưu chiếm 11,2% thời gian train thuần của PKL, so với 1,4% của MF.
- **Quota phiên chính của MF:** tốn khoảng 9:15 (10:59 − 1:44), khớp wall-clock 9,24 h. Giả định không có gì khác chạy giữa hai lần đọc quota.
- **VRAM vượt 10,5 GiB là do prompt dài, không phải rò bộ nhớ.**
  - VRAM đỉnh của `current_logp` tương quan với độ dài prompt: 0,994 (MF) và 0,997 (PKL).
  - Ở MF, 3 prompt dài hơn 200 token có tín hiệu cho 6 dòng VRAM cao nhất: prompt 86 (`main/train/2067`, 218 token) 11,08 GiB; prompt 350 (`main/train/1279`, 214) 11,01; prompt 79 (`main/train/1253`, 208) 10,93.
  - Ở PKL, chỉ 2 dòng vượt 10,5 GiB, cũng ở prompt 86 (10,85 GiB). Đỉnh thấp hơn MF nhờ chia microbatch.
  - VRAM pha `generate` phẳng suốt 480 prompt ở cả hai nhánh. T4 có 14,56 GiB khả dụng.

## 4. Diễn biến train (dùng cho phần phân tích)

### 4.1. Reward, định dạng và tín hiệu theo khối 96 prompt [Đo]

Mỗi ô ghi giá trị MF / PKL. Cột cuối đếm số prompt mà hai lời giải ở hai nhánh giống hệt nhau.

| Prompt | Reward train | Parse `ok` | Thiếu `</answer>` | Tỉ lệ có tín hiệu | Lời giải giống hệt |
|---|---|---|---|---|---:|
| 0–95 | 0,667 / 0,651 | 0,896 / 0,891 | 0,161 / 0,146 | 0,188 / 0,219 | 52 |
| 96–191 | 0,604 / 0,609 | 0,891 / 0,911 | 0,198 / 0,182 | 0,250 / 0,281 | 25 |
| 192–287 | 0,656 / 0,708 | 0,932 / 0,938 | 0,203 / 0,167 | 0,312 / 0,208 | 10 |
| 288–383 | 0,677 / 0,625 | 0,932 / 0,911 | 0,182 / 0,203 | 0,292 / 0,333 | 3 |
| 384–479 | 0,635 / 0,578 | 0,927 / 0,901 | 0,135 / 0,188 | 0,208 / 0,344 | 2 |
| Cả run | 0,648 / 0,634 | 879 / 874 trên 960 | | 0,250 / 0,277 | 92 |

- Lời giải không parse được: MF 81 (68 `invalid`, 13 `missing`); PKL 86 (74 `invalid`, 12 `missing`).
- **Không nhánh nào có xu hướng rõ.** Mỗi khối 192 lời giải, nên sai số chuẩn vào khoảng 2 điểm phần trăm với tỉ lệ parse và 3,5 điểm với reward. Tỉ lệ thiếu `</answer>` lên xuống, không đi một chiều. [Suy ra]
- **Hai policy tách nhau dần.**
  - Hai nhánh dùng cùng prompt và cùng seed sinh, nên khi hai policy còn rất gần nhau thì lời giải sinh ra giống hệt. Prompt 0–2 giống hệt; khác nhau đầu tiên ở prompt 3.
  - Số prompt có lời giải giống hệt giảm từ 52 xuống 2 mỗi khối. [Đo]
  - Với temperature 0,9, chỉ cần đổi một token là phần sau khác hẳn, nên con số này đo độ tách của đường sinh, không đo độ lớn thay đổi. [Suy ra]
- **So cặp reward train theo prompt (MF − PKL):**
  - cả 480 prompt: +0,014 (sai số chuẩn 0,012);
  - nửa sau: +0,040 (sai số chuẩn 0,019).

  Cách chia nửa được chọn sau khi xem dữ liệu, trên reward train vốn nhiễu, nên không dùng làm kết luận. [Đo; cảnh báo: Suy ra]
- **Reward train chỉ là chỉ số nhiễu, không đo chất lượng:** mỗi khối là các prompt khác nhau, chỉ có G = 2, temperature 0,9. Chất lượng phải lấy từ eval trên `test_200_seed42.jsonl`.

### 4.2. Gradient clipping [Đo; diễn giải: Suy ra]

| | MF | PKL |
|---|---|---|
| Norm gradient trước clip (trung vị / p95 / lớn nhất) | 3,10 / 7,38 / 15,2 | 0,217 / 1,60 / 2,57 |
| Bước vượt `max_grad_norm` 1,0 nên bị clip | 232/238 (97,5%) | 46/266 (17,3%) |
| Mức đổi lớn nhất của một phần tử mỗi bước (trung vị / lớn nhất) | 5,9e-6 / 7,7e-6 | 4,9e-6 / 7,8e-6 |

- Optimizer là `AdamW` với weight decay 0, tức là Adam. Adam chia cho √v̂, nên nhân cả gradient với một hằng số gần như không đổi bước cập nhật.
- **Bằng chứng rõ nhất:** trung vị norm gradient của PKL nhỏ hơn MF 14 lần, nhưng mức đổi trọng số mỗi bước của hai nhánh cùng cỡ lr. Ở cả hai nhánh, bước 1 đổi đúng 1,5e-6, bằng lr của bước warmup.
- Vì vậy clip **không làm bước cập nhật nhỏ đi đáng kể**. Tác dụng chủ yếu của nó là cân lại trọng số giữa các bước: bước có gradient lớn bị kéo về ngang bước nhỏ trong các trung bình động của Adam.
- Câu nên dùng trong báo cáo: "gradient clipping kích hoạt ở hầu hết các bước của mean-field, nhưng vì dùng Adam nên tác dụng chủ yếu là cân bằng trọng số giữa các bước, không phải thu nhỏ bước cập nhật".

### 4.3. Clip của PPO và GradScaler [Đo]

| | MF | PKL |
|---|---|---|
| Lệch của ratio ở `μ = 0` (lớn nhất) | 6e-8 | 0 |
| `mean_ratio` ở `μ = 1` | 0,992–1,014 | 0,996–1,004 |
| Ratio từng vị trí ở `μ = 1` | 0,689–1,688 | 0,938–1,061 |
| `clip_fraction` ở `μ = 1` (trung vị / p95 / lớn nhất) | 0 / 0,44% / 1,98% | 0 / 0 / 0 |
| Số vị trí được chấm mỗi nhóm | 214–254 (mọi token của 2 lời giải) | 16 (K × G) |
| Bước GradScaler bỏ qua | 2 | 0 (scale giữ 32768) |

- Ở `μ = 0`, ratio bằng 1 đúng như kỳ vọng: log-prob cũ và mới được tính trên cùng trọng số, cùng vị trí.
- Ở `μ = 1`, clip của PPO hầu như không kích hoạt ở MF và không kích hoạt lần nào ở PKL. Chính sách đổi rất ít giữa hai vòng μ.
- **Hai bước MF bị GradScaler bỏ qua** ở prompt 6 (`μ = 0`, scale 32768 → 16384) và prompt 133 (`μ = 0`, 16384 → 8192).
  - Ở cả hai bước, norm gradient là NaN và trọng số không đổi. Vòng `μ = 1` của cùng nhóm vẫn được áp dụng.
  - Hai bước không liên tiếp, chưa tới ngưỡng dừng khẩn cấp (3 bước liên tiếp, protocol mục 5.3). Mất 2/240 = 0,8% số bước.
  - Smoke của Phước chỉ có 4 bước, nên chưa thấy hiện tượng này.

### 4.4. Mức thay đổi của adapter [Đo; hệ quả: Suy ra]

ΔW = (α/r)·B·A = 2·B·A, tính trên 128 cặp LoRA của mỗi adapter.

| | MF | PKL |
|---|---|---|
| ‖ΔW‖_F mỗi ma trận q/k/v | 0,028–0,036 | 0,028–0,032 |
| ‖ΔW‖_F mỗi ma trận up_proj | 0,050–0,063 | 0,049–0,053 |
| Phần tử lớn nhất của ΔW | 1,64e-4 | 1,50e-4 |
| \|B\| lớn nhất | 4,31e-4 | 3,91e-4 |
| \|A\| lớn nhất (cận khởi tạo 1/√4096 = 0,0156) | 0,0161 | 0,0160 |

- **Thay đổi gần như nằm hết ở B.** Không tensor B nào bằng 0, còn A hầu như vẫn ở mức khởi tạo. Bước 1 chỉ đổi 128 tensor (toàn B), đúng với LoRA khi B khởi tạo bằng 0.
- **Chưa đo được mức thay đổi tương đối so với trọng số gốc**, vì phần phân tích không nạp model.
- **Hệ quả cho eval:** với khoảng 250 bước và lr 3e-6, accuracy có thể chênh nhỏ so với base. Ngoài so accuracy, nên đếm thêm số câu test có output khác base. Nếu gần như không câu nào đổi, kết luận đúng là "adapter gần như không đổi hành vi", không phải "phương pháp không hiệu quả". [Suy ra]

### 4.5. Chạy tiếp từ checkpoint [Đo]

**MF chạy tiếp từ `step_0020`. Kiểm trực tiếp được 4 điều:**
- `global_step` nối từ 8 sang 9, và các bước có tín hiệu đánh số liên tục 1–240;
- scale của GradScaler giữ 16384, không bị đặt lại về 32768;
- lr giữ 3e-6, không warmup lại;
- 480 `completed_prompt_ids` khớp thứ tự trong `metrics.jsonl`, và 0 dòng log bị cắt.

**Trạng thái Adam được khôi phục** [Suy ra]. Nếu Adam bị đặt lại, bước đầu sau khi chạy tiếp sẽ đổi đúng bằng lr (3,00e-6), giống bước 2. Thực tế mức đổi lớn nhất đi liền mạch: 3,06e-6 ở bước 8 (trước khi dừng), 3,08e-6 ở bước 9 (sau khi chạy tiếp), 3,10e-6 ở bước 10.

Kết quả này đóng phần còn mở ở [`E5_AND_RUNTIME.md` mục 5](./E5_AND_RUNTIME.md#5-resume) về GradScaler và lịch lr.

**PKL chạy tiếp từ `step_0460`.**
- 6 prompt 460–465 được chạy hai lần: lần đầu ở phiên trước (sau checkpoint), lần hai ở phiên sau.
- Hai lần cho kết quả trùng tuyệt đối: văn bản lời giải, reward, advantage, vị trí được chấm, log-prob cũ, loss, norm gradient và mức đổi trọng số.
- `global_step` của các bước có tín hiệu liên tục 1–266.

### 4.6. Khởi tạo LoRA khác nhau giữa hai nhánh

**Bằng chứng** [Đo]:
- Hệ số tương quan giữa ma trận A của hai adapter có |r| ≤ 0,007 ở cả 128 ma trận.
- Chênh lệch lớn nhất |A_PKL − A_MF| là 0,0315, gấp khoảng 2 lần cận khởi tạo 0,0156.

Train chỉ dịch mỗi phần tử A tối đa khoảng 266 × 7,8e-6 ≈ 2e-3. Vì vậy chênh lệch này chỉ có thể đến từ khởi tạo: hai nhánh có hai ma trận A ngẫu nhiên độc lập. [Suy ra]

**Nguyên nhân** [Suy ra từ code @ `a02d0d7`]:
- Trong `scripts/train.py`, đường train LLaDA thật (`run_llada_training`) gọi `load_llada`, tức `get_peft_model` của PEFT, mà không gọi `torch.manual_seed(cfg.run.seed)` trước đó. Chỉ đường dummy có đặt seed (dòng 138).
- PEFT khởi tạo A bằng kaiming-uniform từ bộ sinh số ngẫu nhiên của torch, nên `run.seed` không kiểm soát khởi tạo này.
- Chưa xác định vì sao trạng thái bộ sinh số khác nhau giữa hai tiến trình: không kiểm được nếu không chạy lại trên GPU.

**Những gì vẫn giống nhau:**
- B khởi tạo bằng 0, nên hai nhánh bắt đầu từ đúng cùng một policy. Prompt 0–2 cho lời giải giống hệt ở hai nhánh.
- Thứ tự prompt, seed của từng prompt và seed sinh đều trùng.

**Hệ quả** [Suy ra]:
- Không gian con mà LoRA cập nhật (các hàng của A) là ngẫu nhiên và khác nhau ở mỗi nhánh.
- Với 1 seed mỗi nhánh, chênh lệch giữa hai nhánh gồm cả yếu tố khởi tạo, không tách riêng được khỏi tác động của estimator.
- Cũng vì vậy, so hướng của ΔW giữa hai nhánh không có ý nghĩa: cosine của hai ΔW xấp xỉ 0.

**Cách sửa cho lượt sau:** gọi `torch.manual_seed(cfg.run.seed)` trước `load_llada` trong `run_llada_training`. File này thuộc phần của Phước. Lượt này không train lại, vì hai nhánh cần khoảng 21 giờ GPU, quá hạn nộp GĐ2.

## 5. Hạn chế

- **Chỉ 1 seed và 1 lượt chính thức mỗi nhánh** (protocol mục 5.3). Hai nhánh lại không dùng chung khởi tạo LoRA (mục 4.6).
- **Độ dài sinh khác nhau giữa train và eval:** train sinh 128 token, 64 bước; eval sinh 256 token, 128 bước.
- **Tín hiệu thưa:** chỉ 25–28% prompt có tín hiệu. Mỗi nhánh chỉ có khoảng 240–270 bước cập nhật.
- **Hai nhánh chạy ở các phiên Kaggle riêng, bằng hai notebook khác nhau.** Trainer và config giống nhau, nhưng tốc độ sinh chênh 6% giữa các phiên. Vì vậy so tổng thời gian phải tính đến sai lệch này; phần tối ưu mỗi nhóm có tín hiệu không gồm `generate` nên ít bị ảnh hưởng hơn. [Suy ra]
- **Chi tiết phần phụ phiên 1 của nhánh PKL:** Tổng wall-clock 2 phiên đã được xác nhận (`11,05 + 0,55 = 11,60 h`), nhưng log phiên 1 không tách riêng thời gian cài đặt trước train, phần phụ nạp model và quota tuần Kaggle.
- **Prompt dài hơn 200 token vẫn được train** (`overlong_policy: warn`): 8/480 prompt, dài nhất 224 token. Đây là nguyên nhân VRAM vượt 10,5 GiB.

## 6. Chạy lại (nhánh mean-field)

Chạy trên Kaggle, chọn GPU T4 × 2, bật Internet.

1. Import [`notebooks/train_mean_field.ipynb`](../../notebooks/train_mean_field.ipynb) @ `3781be1`.
2. **Phiên pilot.** Trong ô `CONFIG` đặt:
   - `estimators`: `["mean_field"]`;
   - `stop_after_prompts`: `20`;
   - `kaggle_gpu_quota`: quota đã dùng trong tuần.

   Notebook dừng ở checkpoint `step_0020` và chạy `pilot_check` (protocol mục 5.2).
3. **Phiên chính.** Thêm output của version pilot vào Add Input, đặt `stop_after_prompts`: `None`, giữ `start_mode`: `"auto"`. Notebook tìm `latest.json` dưới `/kaggle/input`, chạy tiếp tới prompt 480 rồi đóng gói:
   - `phase2_train_logs_<phiên>.zip`: log;
   - `handoff_<run_id>_<phiên>.zip`: adapter, `HANDOFF.json`.
4. **Nhánh Sampled PKL** do Phong chạy bằng notebook riêng. Notebook ở bước 1 cũng chạy được nhánh này nếu đổi `estimators` thành `["sampled_pkl"]`.
