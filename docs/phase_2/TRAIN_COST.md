# Train chính và chi phí: nhánh Adapted Diffu-GRPO (mean-field)

Người viết: Thi · Nhánh `thi/feature/llada-runtime` · Cập nhật 22/12/2026

Tài liệu ghi lại lượt train chính thức của nhánh mean-field và bảng chi phí cho RQ3. Đây mới là nửa chi phí của RQ3: phần chất lượng (accuracy so với chi phí) chờ kết quả eval của Kiệt. Cột Sampled PKL trong bảng chi phí là TODO, điền khi có log của run `20261221_train_sampled_pkl_k8_n480_s42`.

Quy ước nhãn: **[Đo]** là số đọc thẳng từ file kết quả. **[Suy ra]** là số tính từ số đo, hoặc nhận định có ghi giả định. Seed 42. Thời gian ghi theo UTC (giờ Việt Nam = UTC + 7).

---

## 0. Tóm tắt

- **Train xong 480/480 prompt, không dừng khẩn cấp.** Adapter cuối `step_0480` đã bàn giao (`HANDOFF.json`: `final: true`). [Đo]
- **Tín hiệu học thưa.** 120/480 nhóm có tín hiệu (25%), cho 238 bước cập nhật thật. GradScaler bỏ qua 2 bước. [Đo]
- **Thời gian train thuần là 9,59 giờ, trong đó sinh lời giải chiếm 98,6%.** Trung bình 71,9 s mỗi prompt. [Đo]
- **Phần tối ưu tốn 4,17 s cho mỗi nhóm có tín hiệu.** Đây là con số dùng để so chi phí giữa hai estimator (mục 3.3). [Đo]
- **VRAM đỉnh 11,08 GiB.** Ngưỡng 10,5 GiB của protocol chỉ bị vượt ở các prompt dài hơn 200 token (mục 3.4). [Đo]
- **Chạy tiếp từ pilot không làm lệch trạng thái train.** Kiểm được GradScaler, lịch lr và `global_step`; trạng thái Adam được suy ra là đã khôi phục. Mục này đóng phần còn mở ở [`E5_AND_RUNTIME.md` mục 5](./E5_AND_RUNTIME.md#5-resume). [Đo, Adam: Suy ra]
- **Adapter đổi trọng số rất ít.** Phần tử lớn nhất của ΔW chỉ 1,6e-4, nên kết quả eval có thể chênh nhỏ so với base (mục 4.4). [Đo, hệ quả: Suy ra]

## 1. Bản ghi run [Đo]

| Mục | Giá trị |
|---|---|
| Run ID | `20261221_train_mean_field_n480_s42` |
| Code train | `main` @ `a02d0d774453095bb6d3fff26e21554bd5ea5ec5` (`scripts/train.py`, `configs/train.yaml`) |
| Notebook | [`notebooks/phase2_train_kaggle.ipynb`](../../notebooks/phase2_train_kaggle.ipynb), nhánh `thi/feature/llada-runtime` @ `3781be1` |
| Dữ liệu train | `train.jsonl` SHA-256 `8c14a7cafa413a23f4abec8f29d2be0225218792b7b32c1a00502b20e9384496`; 480 prompt, `shuffle_seed` 42 |
| Thứ tự prompt | `prompt_order_sha256` `b18bf270c89ac584621afcd73b27bb3b7ca276999a56a64dd11d9e7e277a90b6` |
| Config hiệu lực | SHA-256 `376c41b9680f04434b4b438f7f50959e816804b8dccc6dfc69b51d86a321e4b8`; `configs/model.yaml` SHA-256 `99be1e6b72fb77ac6d8ae994c6ffe6701dcbe201c36da9f786b646e488e7328a` |
| Model gốc | `GSAI-ML/LLaDA-8B-Instruct` revision `08b83a6feb34df1a6011b80c3c00c7563e963b07`, NF4 + LoRA (r 32, α 64, dropout 0, q/k/v/up); 41 943 040 tham số train |
| Adapter cuối | `adapter_model.safetensors` SHA-256 `4a96e39cb2741df7962e92f02c639d20f9f2eac851dbbb3e00f5283f03791cdf`; SHA-256 của cả 4 file nằm trong `HANDOFF.json` |
| Môi trường | Kaggle, Tesla T4; Python 3.13.16, torch 2.11.0+cu130, transformers 4.49.0, peft 0.15.1, bitsandbytes 0.50.2 |
| Drive | adapter: `checkpoints/20261221_train_mean_field_n480_s42/`; log hai phiên và README: `large_outputs/phase2_train_mean_field_thi/` |
| Kaggle | notebook `lm49-phase2-train`, mỗi phiên là một version. TODO: link |

| Phiên | Thời gian (UTC) | Prompt | GPU | Lý do dừng | Mã thoát | Tiến trình train | Cài đặt trước train |
|---|---|---|---|---|---|---:|---:|
| Pilot `20261221T170954Z` | 21/12 17:09–17:37 | 0–19 | T4 số 0 | `pilot_checkpoint` (notebook dừng ở `step_0020`) | −15 | 1 610,2 s | 115,6 s |
| Chính `20261221T180744Z` | 21/12 18:06 – 22/12 03:21 | 20–479, chạy tiếp từ `step_0020` | T4 số 0 | `finished` | 0 | 33 132,3 s | 137,3 s |

Cấu hình theo [`EXPERIMENT_PROTOCOL.md`](./EXPERIMENT_PROTOCOL.md) mục 2:
- G = 2 lời giải mỗi prompt; sinh 128 token, 64 bước, block 32, temperature 0,9;
- μ = 2, clip 0,2, lr 3e-6 (warmup 2 bước), `max_grad_norm` 1,0, KL 0, AMP fp16, `grad_scaler_init_scale` 32768.

Hai nhánh chỉ được khác nhau ở `estimator.name`.

## 2. Nguồn số liệu

Mọi số trong mục 3 và 4 đều lấy từ log của notebook, gộp cả hai phiên:
- `runs/<run_id>/metrics.jsonl`: 600 dòng. Mỗi prompt không có tín hiệu có 1 dòng; mỗi prompt có tín hiệu có 2 dòng, ứng với `μ = 0` và `μ = 1`.
- `rollouts.jsonl`, `sessions.jsonl`, `cost.md`;
- `adapter_model.safetensors`, đọc bằng numpy, không nạp model.

Phần `timing` trong `summary.json` chỉ tính phiên chính, nên không dùng cho bảng chi phí.

## 3. Bảng chi phí

### 3.1. Định nghĩa cột (dùng chung cho hai nhánh)

Mỗi cột được tính từ log theo cùng một cách cho cả hai nhánh. Nếu nhánh Sampled PKL cũng chạy bằng notebook @ `3781be1` thì `cost.md` của nó có cùng định dạng, và các dòng dưới đây đọc thẳng được từ đó.

- **Thời gian một pha:** tổng `phase_seconds[pha]` trên mọi dòng của `metrics.jsonl`.
- **Train thuần:** tổng thời gian của 6 pha.
- **Phần tối ưu mỗi nhóm có tín hiệu:** (`old_logp` + `current_logp` + `backward` + `optimizer`) chia cho số nhóm có tín hiệu.
- **Phần phụ:** thời gian tiến trình `scripts/train.py` trừ thời gian train thuần. Gồm nạp model, lưu checkpoint và nạp lại khi chạy tiếp.
- **VRAM:** lấy `phase_peak_vram_gib[pha]` (`torch.cuda.max_memory_allocated`) của từng dòng. Báo trung vị, p95 (numpy, nội suy tuyến tính) và giá trị lớn nhất.

### 3.2. Bảng

| Nhóm | Mục | Mean-field [Đo] | Sampled PKL (K = 8) |
|---|---|---:|---:|
| Lượng công việc | Prompt đã train | 480 | TODO |
| | Lời giải đã sinh | 960 | TODO |
| | Nhóm có tín hiệu | 120 (25,0%) | TODO |
| | Bước cập nhật thật | 238 | TODO |
| | Bước bị bỏ (`grad_scaler_skip` / `nonfinite_loss`) | 2 / 0 | TODO |
| Thời gian theo pha: tổng (số lần gọi; trung bình mỗi lần) | `generate` | 34 031,3 s (480; 70,90 s) | TODO |
| | `reward` | 0,3 s (480; 0,001 s) | TODO |
| | `old_logp` | 94,6 s (120; 0,788 s) | TODO |
| | `current_logp` | 190,9 s (240; 0,795 s) | TODO |
| | `backward` | 210,4 s (240; 0,877 s) | TODO |
| | `optimizer` | 5,0 s (240; 0,021 s) | TODO |
| Thời gian tổng hợp | Train thuần | 34 532,5 s (9,59 h) | TODO |
| | Tỉ lệ `generate` | 98,6% | TODO |
| | Giây mỗi prompt | 71,9 s | TODO |
| | **Phần tối ưu mỗi nhóm có tín hiệu** | **4,17 s** (500,9 s / 120) | TODO |
| | Tiến trình train, mọi phiên | 34 742,5 s (9,65 h) | TODO |
| | Phần phụ | 210,0 s | TODO |
| | Cài đặt trước train, mọi phiên (pip, tải code và dữ liệu) | 252,9 s | TODO |
| VRAM, GiB (trung vị / p95 / lớn nhất) | `generate` | 6,70 / 6,71 / 6,72 | TODO |
| | `old_logp` | 6,33 / 6,35 / 6,37 | TODO |
| | `current_logp` | 9,92 / 10,49 / 11,08 | TODO |
| | `backward` | 9,75 / 10,29 / 10,87 | TODO |
| | `optimizer` | 6,28 / 6,29 / 6,29 | TODO |
| Tài nguyên | GPU-giờ của tiến trình train (1 × T4) | 9,65 | TODO |
| | Wall-clock notebook, cơ sở tính quota Kaggle (protocol mục 4.1) | 0,48 + 9,24 = 9,72 h | TODO |
| | Quota Kaggle trước mỗi phiên | 1:14 (pilot), 1:44 (chính); sau phiên chính: TODO | TODO |

### 3.3. Diễn giải [Suy ra]

- **Thời gian `generate` không phụ thuộc estimator.** Hai nhánh sinh cùng số lời giải với cùng thiết lập (128 token, 64 bước), nên khối lượng tính của mỗi prompt là như nhau.
- **Chênh lệch `generate` giữa hai nhánh, nếu có, đến từ GPU hoặc phiên Kaggle.** Ở E5, cùng code mà tốc độ đã chênh 59–74 s/prompt ([`E5_AND_RUNTIME.md` mục 6.2](./E5_AND_RUNTIME.md#62-thời-gian-sinh-thay-đổi-theo-gpu-và-phiên-đo)). Ngay trong run này, 20 prompt của pilot chạy 75,9 s/prompt, còn phiên chính chạy 71,8 s/prompt.
- **Chi phí riêng của estimator chỉ nằm trong 1,4% thời gian còn lại.** Con số đúng để so hai estimator là **phần tối ưu mỗi nhóm có tín hiệu**, không phải tổng thời gian train.
- **VRAM vượt 10,5 GiB là do prompt dài, không phải rò bộ nhớ.**
  - Trên 240 dòng có tín hiệu, VRAM đỉnh của `current_logp` tương quan 0,994 với độ dài prompt.
  - 3 prompt dài hơn 200 token có tín hiệu cho 6 dòng VRAM cao nhất: prompt 86 (`main/train/2067`, 218 token) 11,08 GiB; prompt 350 (`main/train/1279`, 214) 11,01; prompt 79 (`main/train/1253`, 208) 10,93.
  - VRAM pha `generate` phẳng suốt 480 prompt.
  - T4 có 14,56 GiB khả dụng.

## 4. Diễn biến train (dùng cho phần phân tích)

### 4.1. Reward, định dạng và tín hiệu theo khối 96 prompt [Đo]

| Prompt | Reward train | Parse `ok` | Thiếu `</answer>` | Tỉ lệ có tín hiệu | Giây mỗi prompt |
|---|---:|---:|---:|---:|---:|
| 0–95 | 0,667 | 0,896 | 0,161 | 0,188 | 72,7 |
| 96–191 | 0,604 | 0,891 | 0,198 | 0,250 | 71,2 |
| 192–287 | 0,656 | 0,932 | 0,203 | 0,312 | 72,4 |
| 288–383 | 0,677 | 0,932 | 0,182 | 0,292 | 71,9 |
| 384–479 | 0,635 | 0,927 | 0,135 | 0,208 | 71,6 |
| Cả run | 0,648 | 879/960 | | 0,250 | 71,9 |

- 81 lời giải không parse được: 68 `invalid`, 13 `missing`.
- **Không có xu hướng rõ.** Nửa đầu reward 0,640, nửa sau 0,656. Mỗi khối 192 lời giải, nên sai số chuẩn của reward và tỉ lệ parse vào khoảng 2 điểm phần trăm. Tỉ lệ thiếu `</answer>` lên rồi xuống, không đi một chiều. [Suy ra]
- **Reward train chỉ là chỉ số nhiễu, không đo chất lượng:** mỗi khối là các prompt khác nhau, chỉ có G = 2, temperature 0,9. Chất lượng phải lấy từ eval trên `test_200_seed42.jsonl`.

### 4.2. Gradient clipping [Đo; diễn giải: Suy ra]

- Norm gradient trước clip (238 bước thật): trung vị 3,10, p95 7,38, lớn nhất 15,2. **Có 232/238 bước (97,5%) vượt `max_grad_norm` 1,0 nên bị clip.** [Đo]
- Optimizer là `AdamW` với weight decay 0, tức là Adam.
  - Adam chia cho √v̂, nên nhân cả gradient với một hằng số gần như không đổi bước cập nhật.
  - Vì vậy clip **không làm bước cập nhật nhỏ đi đáng kể**. Tác dụng chủ yếu của nó là cân lại trọng số giữa các bước: bước có gradient lớn bị kéo về ngang bước nhỏ trong các trung bình động của Adam. [Suy ra]
- **Bằng chứng: mức đổi lớn nhất của một phần tử luôn cùng cỡ lr, bất kể norm gradient dao động 0,57–15,2.** [Đo]
  - Bước 1 đổi đúng 1,5e-6, bằng lr của bước warmup.
  - Về sau trung vị 5,9e-6, lớn nhất 7,7e-6.
- Câu nên dùng trong báo cáo: "gradient clipping kích hoạt ở hầu hết các bước, nhưng vì dùng Adam nên tác dụng chủ yếu là cân bằng trọng số giữa các bước, không phải thu nhỏ bước cập nhật".

### 4.3. Clip của PPO và GradScaler [Đo]

- **Ở `μ = 0`, ratio lệch 1 tối đa 6e-8.** Đúng như kỳ vọng: log-prob cũ và mới được tính trên cùng trọng số, cùng vị trí.
- **Ở `μ = 1`:**
  - `mean_ratio` nằm trong khoảng 0,992–1,014; ratio từng vị trí nằm trong khoảng 0,689–1,688;
  - `clip_fraction`: trung vị 0, p95 0,44%, lớn nhất 1,98%.
  - Tức là clip của PPO hầu như không kích hoạt, và chính sách đổi rất ít giữa hai vòng μ.
- **GradScaler bỏ qua 2 bước**, ở prompt 6 (`μ = 0`, scale 32768 → 16384) và prompt 133 (`μ = 0`, 16384 → 8192).
  - Ở cả hai bước, norm gradient là NaN và trọng số không đổi. Vòng `μ = 1` của cùng nhóm vẫn được áp dụng.
  - Hai bước không liên tiếp, chưa tới ngưỡng dừng khẩn cấp (3 bước liên tiếp, protocol mục 5.3). Mất 2/240 = 0,8% số bước.
  - Smoke của Phước chỉ có 4 bước, nên chưa thấy hiện tượng này.

### 4.4. Mức thay đổi của adapter [Đo; hệ quả: Suy ra]

- Mức thay đổi trọng số là ΔW = (α/r)·B·A = 2·B·A, tính trên 128 cặp LoRA.
  - Chuẩn Frobenius mỗi ma trận: q/k/v 0,028–0,036; up_proj 0,050–0,063.
  - Phần tử lớn nhất của ΔW là 1,64e-4.
- **Thay đổi gần như nằm hết ở B.**
  - |B| lớn nhất là 4,31e-4, và không tensor B nào bằng 0.
  - |A| lớn nhất là 0,0161, trong khi cận khởi tạo của A là 1/√4096 = 0,0156. Tức là A hầu như còn ở mức khởi tạo.
  - Bước 1 chỉ đổi 128 tensor (toàn B), đúng với LoRA khi B khởi tạo bằng 0.
- **Chưa đo được mức thay đổi tương đối so với trọng số gốc**, vì phần phân tích không nạp model.
- Hệ quả cho eval: với 238 bước, lr 3e-6, accuracy có thể chênh nhỏ so với base. Ngoài so accuracy, nên đếm thêm số câu test có output khác base. Nếu gần như không câu nào đổi, kết luận đúng là "adapter gần như không đổi hành vi", không phải "phương pháp không hiệu quả". [Suy ra]

### 4.5. Chạy tiếp từ pilot

- **Kiểm trực tiếp được 4 điều** [Đo]:
  - `global_step` nối từ 8 sang 9, và các bước có tín hiệu đánh số liên tục 1–240;
  - scale của GradScaler giữ 16384, không bị đặt lại về 32768;
  - lr giữ 3e-6, không warmup lại;
  - 480 `completed_prompt_ids` khớp thứ tự trong `metrics.jsonl`, và 0 dòng log bị cắt.
- **Trạng thái Adam được khôi phục** [Suy ra]. Nếu Adam bị đặt lại, bước đầu sau khi chạy tiếp sẽ đổi đúng bằng lr (3,00e-6), giống bước 2. Thực tế mức đổi lớn nhất đi liền mạch: 3,06e-6 ở bước 8 (trước khi dừng), 3,08e-6 ở bước 9 (sau khi chạy tiếp), 3,10e-6 ở bước 10. [Đo]

## 5. Hạn chế

- **Chỉ 1 seed và 1 lượt chính thức mỗi nhánh** (protocol mục 5.3). Train trên GPU không tất định đến từng bit: ở E5, hai lượt cùng seed lệch nhau 2,8% norm gradient.
- **Độ dài sinh khác nhau giữa train và eval:** train sinh 128 token, 64 bước; eval sinh 256 token, 128 bước.
- **Chỉ 25% prompt có tín hiệu.** 360/480 prompt không đóng góp gradient, nên cả run chỉ có 238 bước cập nhật.
- **Hai nhánh chạy ở hai phiên Kaggle riêng**, không chung một phiên T4 × 2, và tốc độ dao động giữa các phiên. So thời gian tổng giữa hai nhánh phải tính đến sai lệch này; phần tối ưu mỗi nhóm có tín hiệu ít bị ảnh hưởng hơn vì không gồm `generate`. [Suy ra]
- **Prompt dài hơn 200 token vẫn được train** (`overlong_policy: warn`): 8/480 prompt, dài nhất 224 token. Đây là nguyên nhân VRAM vượt 10,5 GiB.

## 6. Chạy lại

Chạy trên Kaggle, chọn GPU T4 × 2, bật Internet.

1. Import [`notebooks/phase2_train_kaggle.ipynb`](../../notebooks/phase2_train_kaggle.ipynb) @ `3781be1`.
2. **Phiên pilot.** Trong ô `CONFIG` đặt:
   - `estimators`: `["mean_field"]`;
   - `stop_after_prompts`: `20`;
   - `kaggle_gpu_quota`: quota đã dùng trong tuần.

   Notebook dừng ở checkpoint `step_0020` và chạy `pilot_check` (protocol mục 5.2).
3. **Phiên chính.** Thêm output của version pilot vào Add Input, đặt `stop_after_prompts`: `None`, giữ `start_mode`: `"auto"`. Notebook tìm `latest.json` dưới `/kaggle/input`, chạy tiếp tới prompt 480 rồi đóng gói:
   - `phase2_train_logs_<phiên>.zip`: log;
   - `handoff_<run_id>_<phiên>.zip`: adapter, `HANDOFF.json`.
4. **Nhánh Sampled PKL:** giữ nguyên notebook, chỉ đổi `estimators` thành `["sampled_pkl"]`. Run ID lấy theo `run_ids` trong `CONFIG`.
