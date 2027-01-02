# E5 và runtime LLaDA trên Kaggle (GĐ2)

Người viết: Thi · Nhánh `thi/feature/llada-runtime` · Cập nhật 20/12/2026

Tài liệu trả lời bốn câu hỏi:

1. Phần model và sinh lời giải của Thi có chạy đúng trên T4 trong pipeline GĐ2 không?
2. E5 có đạt tiêu chí [mục 5 của Master Design](../phase_1/06_MASTER_DESIGN.md#5-kiểm-tra-reward-và-e5) với cả Sampled PKL và mean-field (Adapted Diffu-GRPO) không?
3. Checkpoint và resume có khôi phục đúng trạng thái huấn luyện không?
4. Chi phí thật là bao nhiêu, để nhóm chốt quy mô huấn luyện?

Quy ước nhãn: **[Đo]** là số đọc thẳng từ file kết quả. **[Suy ra]** là số tính từ số đo, có ghi giả định. Mọi lượt dùng seed 42. Thời gian ghi theo UTC (giờ Việt Nam = UTC + 7).

---

## 0. Tóm tắt

| Lượt | Run ID | Code chạy | Kết quả |
|---|---|---|---|
| Runtime check | `20261220T070912Z` | `thi/feature/llada-runtime` @ `e2c9952`, [`notebooks/verification/verify_runtime_t4.ipynb`](../../notebooks/verification/verify_runtime_t4.ipynb) chế độ `runtime_check` | **Đạt 5/5 bước** |
| E5 | `20261220T112248Z` | `phuoc/feature/e5-integration` @ `b503913`, [`notebooks/verification/verify_e5_and_resume.ipynb`](../../notebooks/verification/verify_e5_and_resume.ipynb) @ `a1e71dd` | **Cả hai estimator đạt mục 5** (chấm lại theo đúng mục 5, xem 4.3) |
| Resume | `20261220T125358Z` | `b503913`, notebook @ `45c255c`, chế độ `resume_only` | **Đạt.** Adapter và trạng thái Adam được khôi phục. GradScaler và lịch lr chưa kiểm được (mục 5) |

**Kết luận:**

- **Pipeline GĐ2 chạy trọn từ rollout tới cập nhật LoRA trên 1 T4** cho cả hai estimator. VRAM đỉnh 9,64 GiB (Sampled PKL) và 9,87 GiB (mean-field) trên 14,56 GiB khả dụng. [Đo]
- **Sinh lời giải chiếm khoảng 99% thời gian.** Mỗi prompt (G = 2, 128 token) mất 59–74 s tùy GPU và phiên. 10 giờ GPU tương ứng khoảng **480–600 prompt mỗi nhánh**. [Suy ra, mục 6]
- **Tín hiệu học thưa.** Trong 10 prompt dev, 2 prompt (Sampled PKL) và 3 prompt (mean-field) có reward khác nhau. Với hai điều kiện dừng `stop_after_consecutive_no_signal: 10` và `stop_after_consecutive_no_real_update: 10` trong `configs/train.yaml`, lượt train gần như chắc chắn dừng sớm (mục 6.4). [Suy ra]
- **Gradient của Sampled PKL (K = 1) nhỏ hơn mean-field 3–5 bậc.** AdamW vẫn đẩy trọng số đi cùng cỡ, nhưng log-prob tại vị trí được chấm gần như không đổi sau cập nhật (mục 4.4). [Đo]
- **Huấn luyện không tất định đến từng bit trên GPU.** Lời giải và reward lặp lại chính xác, còn gradient của hai lượt chạy cùng seed lệch nhau tới 2,8% (mục 5). [Đo]

---

## 1. Lượt chạy và bằng chứng

| Lượt | Thời gian (UTC) | Quota đã dùng trước lượt | GPU | File kết quả |
|---|---|---|---|---|
| Runtime check | 2026-12-20 07:09–07:22 | 0:00 (notebook ghi nhầm ngày "2026-12-21") | 2× T4, dùng GPU 0 và GPU 1 cho tiến trình nạp lại adapter | `phase2_runtime_results.zip` |
| E5 | 2026-12-20 11:22–11:44 | 0:37 | 2× T4: Sampled PKL trên GPU 0, mean-field trên GPU 1 | `phase2_e5_results.zip` |
| Resume | 2026-12-20 12:53–13:07 | 0:59 | 2× T4: lượt có cắt trên GPU 0, lượt tham chiếu trên GPU 1 | `phase2_e5_results (1).zip` |

Mỗi zip chứa `*_result.json` (cấu hình, commit, kiểm tra, thời gian), log tiến trình, và với E5/resume thêm `metrics.jsonl`, `rollouts.jsonl`, `summary.json`, metadata checkpoint. Notebook bỏ các file trên 5 MiB (adapter `.safetensors`, `trainer_state.pt`).

- Bản dùng chung nằm trên Drive nhóm, thư mục `large_outputs/phase2_e5_runtime_thi/`, chia theo lượt (`1_runtime_check_…`, `2_e5_…`, `3_resume_…`), kèm `README.md` giải thích từng loại file.
- Bản trên máy Thi nằm ở `outputs/results/phase2_{runtime,e5,e5_resume}_<run_id>/`. Thư mục này bị gitignore.
- Lượt resume chạy notebook bản `45c255c` (import từ máy, có chế độ `resume_only`). Trường `notebook_branch_commit` trong JSON ghi `a1e71dd` vì lúc chạy `45c255c` chưa được push.
- Lượt tham chiếu của phép thử resume (`e5_resume_ref_…`) không được đóng gói riêng. Số liệu từng bước của nó chỉ còn trong `resume_check.per_prompt` của `phase2_e5_result.json` (lượt `20261220T125358Z`). Bản tóm tắt của lượt này nằm trong `process_logs/resume_ref.stdout.txt`.

---

## 2. Cấu hình

### 2.1. Model, sinh và môi trường [Đo]

- **Model** · `GSAI-ML/LLaDA-8B-Instruct` @ `08b83a6feb34df1a6011b80c3c00c7563e963b07`, NF4 4-bit, compute fp16 ([`configs/model.yaml`](../../configs/model.yaml)).
- **LoRA** · r = 32, α = 64, gắn vào `q_proj`, `k_proj`, `v_proj`, `up_proj`: 41.943.040 tham số fp32. E5 tắt dropout (`lora_dropout_override: 0.0`) để ratio ở μ = 0 bằng đúng 1.
- **Sinh khi train** · 128 token, 64 bước khử nhiễu, block 32, temperature 0,9, `low_confidence`.
- **Sinh khi đánh giá (E3)** · 256 token, 128 bước, block 32, temperature 0.
- **Thư viện** · Python 3.13.16, torch 2.11.0+cu130, transformers 4.49.0, peft 0.15.1, bitsandbytes 0.50.2, accelerate 1.4.0, huggingface_hub 0.36.2.

### 2.2. Cấu hình E5 (`configs/e5.yaml` @ `b503913`)

G = 2, sinh từng lời giải, K = 1 vị trí mỗi lời giải (Sampled PKL), μ = 2, clip ε = 0,2, lr 3e-6 hằng, warmup 0, weight decay 0, KL 0, `max_grad_norm` 1,0, AMP fp16 có GradScaler, bỏ qua nhóm reward đồng nhất.

Notebook truyền thêm `--train-jsonl dev.jsonl` và `--max-prompts 10`. E5 chạy trên 10 prompt đầu của tập dev 20 câu (ID E3). Adapter của E5 chỉ để kiểm tra, không dùng tiếp.

### 2.3. Dữ liệu [Đo]

- **Nguồn** · GSM8K chính thức, GitHub `openai/grade-school-math` @ `3101c7d5072418e28b9008a6636bde82a006892c`, SHA-256 train `17f347dc…3465`, test `3730d312…9d14`.
- **Chuẩn bị** · `scripts/prepare_data.py` của Kiệt cho ra 7.453 / 20 / 1.319 mẫu (train / dev / test).
- **Đối chiếu bản Drive** · SHA-256 của ba file đã chuẩn bị trùng với bản Kiệt để trên Drive: train `8c14a7ca…4384496`, dev `8d5c4a45…0f70`, test `2f49381f…2c2a`.
- **Lưu ý** · Manifest trên Drive ghi `dataset_commit e53f048856ff…`. Đây là một revision của bộ dữ liệu Hugging Face `openai/gsm8k`, không phải commit GitHub ở trên. Nội dung file vẫn khớp vì SHA trùng.

### 2.4. Khác biệt giữa Adapted Diffu-GRPO và d1 gốc

Nhánh mean-field của E5 là baseline Adapted Diffu-GRPO. Bảng so với code d1 (`diffu-grpo/slurm_scripts/train.yaml`, `gsm_base.sbatch`, `diffu_grpo_trainer.py`):

| Thành phần | d1 (GSM8K) | LM49 E5 |
|---|---|---|
| Phần bị che khi tính log-prob | Toàn bộ completion, kể cả EOS đệm (`is_mask_completion = ~prompt_index`) | Chỉ token nội dung trước token kết thúc |
| Che prompt | `p_mask_prompt` 0,15 | 0 |
| Advantage | Chỉ trừ trung bình nhóm (`advantages = rewards - mean_grouped_rewards`) | Trừ trung bình, chia độ lệch chuẩn |
| Reward | 5 hàm: đúng đáp án 2,0 + định dạng/số nguyên tối đa 0,5 mỗi hàm | Đúng/sai 0/1 |
| G; số lần dùng lại rollout | 6; 12 | 2; 2 |
| Clip ε; `max_grad_norm` | 0,5; 0,2 | 0,2; 1,0 |
| KL β; weight decay; Adam β₂ | 0,04; 0,1; 0,99 | 0; 0; 0,999 (mặc định PyTorch) |
| LoRA rank | 128 | 32 |
| Sinh | 256 token, 128 bước | 128 token, 64 bước |
| Độ chính xác số | bf16 trên A100 | fp16 + GradScaler trên T4 |

---

## 3. Runtime check (phần A của Thi) [Đo]

| Bước | Kết quả |
|---|---|
| 1. Nạp model + LoRA | 41.943.040 tham số train được (fp32). VRAM sau nạp 5,456 GiB. Tải 65,2 s, nạp 73,8 s |
| 2. Tái lập E3 (256 token, temperature 0, dev 641/665/702) | Số token prompt khớp E3 (158/147/132). **Văn bản trùng E3 3/3**, đúng 3/3. Thời gian 87,5–91,4 s/câu, E3 GĐ1 là 74,0–76,6 s/câu |
| 3. Rollout G = 2, 128 token, temperature 0,9 (dev 957/1503/3229) | 3/3 nhóm có hai lời giải khác nhau. 0/3 nhóm có reward khác nhau ([0,0], [1,1], [1,1]). 33,1–39,2 s mỗi lời giải. Đỉnh 6,197 GiB |
| 4. Forward + backward một nhóm G = 2 (252 token nội dung) | Loss hữu hạn, 256 tensor LoRA có gradient, norm 12,56. Đỉnh 9,963 GiB, 1,64 s |
| 5. Lưu và nạp lại adapter | Nhiễu LoRA (std 0,01) làm đổi output. Tiến trình con trên GPU 1 nạp lại adapter cho **output trùng**. RAM trống thấp nhất 26,38 GiB khi hai model cùng nạp |

- **Lỗi đã sửa trước lượt này** · `generate_group` từng chạy dưới `torch.inference_mode()`. LLaDA lưu bảng sin/cos của rotary embedding vào cache ở lần forward đầu. Bảng này thành inference tensor nên backward sau đó báo "Inference tensors cannot be saved for backward". Commit `e2c9952` đổi sang `torch.no_grad()` và thêm test tái hiện lỗi (`test_backward_works_after_generation_fills_model_cache`).
- **Thời gian bước 2 chậm hơn E3 18–19%** cho cùng văn bản. Chỉ đo trong một phiên, chưa rõ nguyên nhân. Trong các lượt E5, cùng một văn bản đã chênh khoảng 6% giữa hai GPU của một phiên và 5–12% giữa hai phiên (mục 6.2). Ước ngân sách ở mục 6 dùng thời gian đo trong chính E5.
- **Thang logit** · Ở bước khử nhiễu đầu, trên 3 prompt, 100% vị trí có logit top-1 và top-2 lớn hơn 11,09 = ln(65504), giá trị lớn nhất của fp16. Logit lớn nhất 22,34–22,55.
  - Hệ quả cho E4 [Suy ra]: d1 tính `logits.exp()` cho nhiễu Gumbel theo `model.dtype`. Bản vá T4 của E4 đổi dtype sang fp16, nên `exp` tràn thành `inf`. `argmax` khi đó chọn token có ID nhỏ nhất trong các token tràn số, không phải mẫu theo temperature 0,9. Rollout E4 vì vậy nhiều khả năng không phải mẫu đúng phân phối. Phạm vi đo chỉ gồm bước đầu và 3 prompt.
  - `generation.py` của GĐ2 tính nhiễu Gumbel bằng float64 nên không bị.

---

## 4. E5

### 4.1. Đối chiếu tiêu chí mục 5 của Master Design [Đo]

| Tiêu chí | Sampled PKL | Mean-field |
|---|---|---|
| Có nhóm do model sinh nhận reward khác nhau | 2/10 (prompt 6, 8) | 3/10 (prompt 6, 7, 8) |
| Loss hữu hạn | 4/4 bước | 6/6 bước |
| Gradient trước clipping hữu hạn và khác 0 | 4/4 bước, norm 1,67e-5 – 4,76e-3 | 5/6 bước, norm 2,78–4,46. Bước prompt 8, μ = 0 có gradient NaN |
| Optimizer cập nhật, LoRA thay đổi | 4 bước cập nhật thật, 128–256 tensor đổi | 5 bước cập nhật thật. Bước NaN bị GradScaler bỏ qua, không tensor nào đổi |
| Dùng lại rollout | Ratio ở μ = 0 bằng đúng 1,0. Số vị trí bằng nhau giữa μ = 0 và μ = 1 (2 vị trí) | Ratio ở μ = 0 bằng đúng 1,0. Số vị trí bằng nhau (252 hoặc 247) |
| Clipping khi ratio vượt ngưỡng | Không có ratio nào vượt ngưỡng trên GPU (clip fraction 0). Kiểm bằng test CPU của Phong (`test_ratio_and_clipping_for_both_advantage_signs`) | Ratio ở μ = 1 nằm trong 0,941–1,051, clip fraction 0. Như cột bên |
| Tài nguyên | Đủ revision, seed, cấu hình, VRAM đỉnh, thời gian từng pha | Như cột bên |

Việc giữ đúng vị trí, target và `old_logp` giữa các lần dùng lại chỉ được kiểm gián tiếp trên GPU: ratio ở μ = 0 bằng 1 và số vị trí không đổi. Phép so trực tiếp nằm trong test CPU của Phong (`test_rollout_reuse_lora_snapshot_and_gradients`).

### 4.2. Từng bước cập nhật [Đo]

| Prompt, μ | Reward | Sampled PKL: norm gradient / Δ trọng số (L2) / ratio | Mean-field: norm gradient / Δ trọng số (L2) / ratio |
|---|---|---|---|
| 6, μ0 | [0, 1] | 4,48e-3 / 0,01350 / 1,0 | 3,13 / 0,01502 / 1,0 |
| 6, μ1 | [0, 1] | 4,76e-3 / 0,01360 / 0,999993 | 2,78 / 0,01662 / 0,99919 |
| 7, μ0 | MF: [1, 0] | không có tín hiệu | 3,60 / 0,01267 / 1,0 |
| 7, μ1 | MF: [1, 0] | — | 3,57 / 0,01272 / 0,99853 |
| 8, μ0 | [0, 1] | 1,67e-5 / 0,01034 / 1,0 | NaN, GradScaler bỏ qua, scale 65536 → 32768 |
| 8, μ1 | [0, 1] | 1,67e-5 / 0,00837 / 1,0 | 4,46 / 0,01033 / 1,0 |

Ở bước đầu (prompt 6, μ0) chỉ 128 tensor đổi: LoRA khởi tạo ma trận B bằng 0 nên gradient của A bằng 0. Từ bước thứ hai cả 256 tensor đổi. Mọi bước có thay đổi phần tử lớn nhất khoảng 3,0e-6, bằng lr.

### 4.3. Chấm đúng mục 5 của Master Design

Notebook bản `a1e71dd` bắt *mọi* bước phải sạch nên lúc chạy báo mean-field không đạt vì bước NaN. Mục 5 chỉ đòi *có ít nhất một* bước sạch. GradScaler bỏ bước có gradient không hữu hạn là cơ chế bình thường của AMP fp16. E4 cũng gặp một lần ở bước 0.

Bản `45c255c` sửa cách chấm và đếm riêng số bước bị bỏ qua. Chấm lại trên cùng file của lượt `20261220T112248Z` cho kết quả cả hai estimator đạt. File `phase2_e5_result.json` trong zip vẫn giữ kết luận cũ của bản `a1e71dd`. Bảng 4.1 và 4.2 tính thẳng từ `metrics.jsonl`.

### 4.4. Nhận xét

**Gradient Sampled PKL rất nhỏ.**
- Với K = 1, mỗi nhóm chỉ chấm 2 vị trí, so với 247–252 vị trí của mean-field.
- AdamW chuẩn hóa theo độ lớn gradient, nên Δ trọng số của hai nhánh cùng cỡ (0,008–0,017). Nhưng log-prob tại vị trí được chấm gần như không đổi: ratio ở μ1 là 0,999993 (prompt 6) và 1,0 (prompt 8), so với 0,99919 và 0,99853 của mean-field.
- Gradient ở prompt 8 nhỏ hơn prompt 6 khoảng 270 lần, nên cả m̂ và √v̂ của AdamW đều do gradient prompt 6 chi phối. Bước cập nhật ở prompt 8 vì vậy đi theo hướng momentum cũ, mỗi phần tử dịch khoảng bằng lr (lớn nhất 2,93e-6). [Suy ra]
- Giả thuyết: vị trí được chọn thường là token model đã gần chắc chắn (p ≈ 1), nên ∇log p ≈ 0. Trainer chưa ghi vị trí và `old_logp` từng vị trí nên chưa kiểm được.

**Hai nhánh sinh gần như cùng lời giải.**
- Hai nhánh cùng seed và cùng model gốc, nên prompt 0–6 cho lời giải trùng nhau.
- Sau khi mỗi nhánh cập nhật ở prompt 6 theo gradient riêng, chỉ một lời giải khác nhau: prompt 7, lời giải 1, mean-field ra 6 thay vì 66. Đó là nguồn của nhóm tín hiệu thứ ba của mean-field. Tổng cộng 19/20 lời giải trùng nhau.
- Chênh lệch tỉ lệ tín hiệu 20% và 30% đến từ đúng một lời giải, nên chưa nói được gì về chất lượng của hai estimator.

**Bộ chấm chặt làm mất một nhóm tín hiệu.**
- 2/20 lời giải bị chấm `invalid` dù có đủ `</answer>`, vì trong đáp án có chữ đi kèm con số:
  - Prompt 3, lời giải 0: `\boxed{240} minutes.` 240 là đáp án đúng nhưng reward bằng 0. Lời giải còn lại ra 44, nên nếu nới bộ chấm, prompt 3 thành một nhóm tín hiệu.
  - Prompt 6, lời giải 0: `\boxed{4500 \text{ gallons} of water in June}`. 4500 sai (đáp án 1800), nên nới bộ chấm cũng không đổi gì: prompt 6 vẫn có tín hiệu nhờ lời giải 1 đúng.
- Tín hiệu ở prompt 8 đến từ hai đáp án đều parse được: 9 (sai) và 6 (đúng).
- Đây là quy tắc có chủ ý của bộ chấm GĐ1 (`math_answers.py`: nội dung đáp án phải chỉ là một con số). Giữ hay nới là quyết định của nhóm. Nếu nới, reward và evaluator phải đổi cùng lúc.

**Độ dài và định dạng** (20 lời giải, giống nhau ở hai nhánh):
- 70% lời giải kéo dài tới hết cửa sổ: `end_index` = 126, hai vị trí cuối là `<|eot_id|>` và EOS. Nhóm này gồm cả lời giải kết thúc đủ `</answer>` lẫn lời giải bị cắt giữa chừng (prompt 1, lời giải 0, dừng ở `\boxed{14}`).
- 10% thiếu `</answer>`: một lời giải bị cắt như trên, một lời giải bỏ hẳn thẻ `<answer>` nhưng vẫn parse được (prompt 4, lời giải 1).
- 90% parse được. Không lời giải nào còn mask sót.
- Số token nội dung gần như cố định (14/20 lời giải có 126 token), liên quan tới quyết định về token kết thúc của Phước và Phong.

**Mọi bước mean-field đều bị clip gradient** (norm 2,78–4,46 > 1,0). Sampled PKL không bị.

**Cờ `hit_length_budget` của `generation.py` không đo được việc bị cắt.**
- Cờ này bằng True khi không có token kết thúc nào. Trong E5 nó luôn False, vì LLaDA luôn đặt `<|eot_id|>` và EOS trong cửa sổ, kể cả khi lời giải bị cắt.
- Notebook E5 dùng `end_index ≥ gen_length − 2`, tức "kéo dài tới hết cửa sổ", chứ không phải "bị cắt". TODO (Thi): đổi định nghĩa hoặc bỏ cờ này.

---

## 5. Resume

### 5.1. Lần 1 (trong lượt E5): chưa đủ

Lượt E5 cắt sau prompt 2 trên 4 prompt. Lời giải và reward trùng ở cả hai phía điểm cắt, nhưng 4 prompt này không có tín hiệu nên trọng số chưa đổi lần nào. Lần này chỉ chứng minh được việc sinh lời giải lặp lại đúng. Bản `45c255c` chấm trường hợp này là `weak` và đổi mặc định sang cắt sau prompt 7 trên 9 prompt.

### 5.2. Lần 2 (`20261220T125358Z`, Sampled PKL, 9 prompt, cắt sau prompt 7) [Đo]

- Lượt tham chiếu chạy liền 9 prompt trên GPU 1.
- Lượt có cắt chạy trên GPU 0:
  - phần 1 bị dừng sau khi lưu `step_0007` (mã thoát −15, 563 s);
  - phần 2 chạy tiếp bằng `--resume …/latest.json` (mã thoát 0, 180 s).

| Prompt | Phía | Văn bản, reward | Norm gradient: tham chiếu / có resume | Δ trọng số: tham chiếu / có resume |
|---|---|---|---|---|
| 0–5 | trước cắt, không tín hiệu | trùng | — | 0 / 0 |
| 6, μ0 | trước cắt | trùng | 4,399e-3 / 4,523e-3 | 0,013486 / 0,013487 |
| 6, μ1 | trước cắt | trùng | 4,524e-3 / 4,721e-3 | 0,013574 / 0,013585 |
| 7 | sau cắt, không tín hiệu | trùng | — | 0 / 0 |
| **8, μ0** | **bước đầu sau resume** | trùng | 1,653e-5 / 1,676e-5 | **0,010321 / 0,010330** |
| 8, μ1 | sau cắt | trùng | 1,655e-5 / 1,671e-5 | 0,008349 / 0,008358 |

**Kết luận:**

- **Adapter và trạng thái AdamW được khôi phục.** Gradient ở prompt 8 nhỏ hơn prompt 6 khoảng 270 lần, nên độ lớn bước ở prompt 8 do momentum mang từ prompt 6 quyết định. Nếu trạng thái Adam bị mất, bước này sẽ khác hẳn. Thực tế nó khớp tham chiếu tới 0,1%, cùng mức chênh giữa hai lượt chạy mới trước điểm cắt (0,01–0,08%). Đây là bằng chứng mạnh, không phải phép so trọng số từng bit.
- **Không tất định đến từng bit.** Ở prompt 6, μ0, loss của hai lượt chạy mới giống hệt nhau nhưng norm gradient lệch 2,8%. Giữa phiên E5 và phiên resume, cùng bước này có norm 4,476e-3, 4,399e-3 và 4,523e-3. Lời giải và reward thì lặp lại chính xác. Chạy lại cùng seed vì vậy cho trọng số gần bằng chứ không bằng tuyệt đối, và hai lượt có thể lệch dần sau vài trăm prompt.

**Chưa kiểm được:**

- **GradScaler** · scale giữ 65536 suốt lượt, giá trị khôi phục trùng giá trị mặc định.
- **Lịch lr** · `e5.yaml` dùng lr hằng, warmup 0. `train.yaml` có warmup 2.
- **RAM** · chế độ `resume_only` không ghi RAM tối thiểu.

Hai mục đầu nên có test CPU bên trainer.

---

## 6. Chi phí và quy mô huấn luyện

### 6.1. Thời gian từng pha trong E5 (10 prompt) [Đo]

| Pha | Sampled PKL (GPU 0) | Mean-field (GPU 1) | VRAM đỉnh |
|---|---|---|---|
| Sinh lời giải | 736,0 s (10 lần) | 690,2 s (10 lần) | 6,68 GiB |
| Chấm reward | 0,006 s | 0,006 s | — |
| `old_logp` | 1,6 s (2 lần) | 2,2 s (3 lần) | 6,19 / 6,31 GiB |
| `current_logp` | 3,4 s (4 lần) | 4,6 s (6 lần) | **9,64 / 9,87 GiB** |
| Backward | 3,5 s (4 lần) | 5,2 s (6 lần) | 9,51 / 9,70 GiB |
| Optimizer | 0,2 s (4 lần) | 0,4 s (6 lần) | 6,28 GiB |
| **Trung bình mỗi prompt** | **74,5 s** | **70,3 s** | |

Phần cập nhật tốn khoảng 4 s cho mỗi prompt có tín hiệu. RAM trống thấp nhất khi hai trainer chạy song song là 26,1 / 31,35 GiB.

### 6.2. Thời gian sinh thay đổi theo GPU và phiên [Đo]

| Phiên | GPU 0 | GPU 1 |
|---|---|---|
| E5 (11:22 UTC) | 73,6 s/prompt | 69,0 s/prompt |
| Resume (12:53 UTC) | 66,2 s/prompt | 59,3 s/prompt |

Ở phiên E5, prompt 0–6 cho văn bản trùng nhau trên hai GPU mà GPU 1 vẫn nhanh hơn khoảng 6%. Cùng prompt 0–4 trên GPU 0, phiên resume nhanh hơn phiên E5 5–12%. Khối lượng tính mỗi prompt gần như cố định (128 token, 64 bước), nên chênh lệch đến từ phần cứng hoặc phiên chứ không từ code.

### 6.3. Ước quy mô [Suy ra]

- **10 giờ GPU mỗi nhánh** ≈ 36.000 s / (59–74 s) ≈ **480–600 prompt**, chưa trừ khoảng 2–3 phút tải và nạp model.
- **Số prompt có tín hiệu** với tỉ lệ 20–30% đo trên 10 prompt dev: khoảng **100–180 prompt**, mỗi prompt 2 bước cập nhật. Tỉ lệ trên tập train có thể khác vì mẫu rất nhỏ.
- **Quota** · Giữa đầu phiên E5 và đầu phiên resume, quota tăng từ 0:37 lên 0:59, tức 22 phút. Phiên E5 dùng 2 GPU trong ít nhất 21,5 phút.
  - Nếu Kaggle tính gấp đôi cho T4 × 2, riêng phiên E5 đã tốn ít nhất 43 phút, lớn hơn mức tăng đo được. Vậy Kaggle tính quota theo thời gian phiên, không theo số GPU, và chạy hai nhánh song song trên T4 × 2 chỉ tốn quota một lần.
  - Kết luận vẫn đúng nếu trong khoảng đó còn hoạt động GPU khác, vì hoạt động khác chỉ làm mức tăng lớn hơn. Có thể có hoạt động khác: từ đầu runtime check tới đầu E5, quota tăng 37 phút, trong khi phiên runtime chỉ khoảng 13 phút cộng thời gian cài đặt.
  - Giả định: số quota do người chạy nhập tay từ giao diện Kaggle.
- Một phiên Kaggle tối đa 12 giờ, nên 10 giờ train một lượt vừa một phiên nếu không gặp sự cố. Resume đã kiểm ở mục 5 cho trường hợp phải chia phiên.

### 6.4. Rủi ro dừng sớm của `train.yaml` [Suy ra]

`configs/train.yaml` (`b503913`) có hai điều kiện dừng hẳn:

- `stop_after_consecutive_no_signal: 10`: dừng khi gặp 10 prompt liên tiếp không có tín hiệu.
- `stop_after_consecutive_no_real_update: 10`: dừng khi có 10 lần liên tiếp không cập nhật thật, áp dụng sau warmup. Bộ đếm tăng ở mỗi prompt không có tín hiệu (`trainer.py` dòng 787) và ở mỗi bước bị bỏ qua, kể cả bước bị GradScaler bỏ (dòng 1040). Nó chỉ về 0 khi có bước cập nhật thật, nên sau warmup chạm ngưỡng ít nhất sớm bằng điều kiện thứ nhất.

Chỉ tắt điều kiện thứ nhất thì train vẫn dừng sớm như cũ. Bảng dưới là xác suất điều kiện thứ nhất xảy ra, giả sử các prompt độc lập, với tỉ lệ tín hiệu như E5:

| Số prompt | Tỉ lệ tín hiệu 30% | Tỉ lệ tín hiệu 20% |
|---|---|---|
| 128 (`max_prompts` hiện tại) | 68% khả năng dừng sớm | 97% |
| 480 | 99% | ≈ 100% |

Trong chính E5, Sampled PKL đã có 6 prompt liên tiếp không tín hiệu (prompt 0–5).

---

## 7. Rủi ro và việc cần nhóm quyết

| Vấn đề | Người quyết | Đề xuất |
|---|---|---|
| `stop_after_consecutive_no_signal: 10` và `stop_after_consecutive_no_real_update: 10` gần như chắc chắn dừng train sớm (6.4) | Phước | Đổi **cả hai**: tắt, hoặc nâng lên mức khó xảy ra khi tỉ lệ tín hiệu 20–30% (ví dụ ≥ 40). Chỉ đổi một thì train vẫn dừng sớm |
| `max_prompts: 128` ứng với khoảng 2,5 giờ GPU | Phước | Chốt theo 6.3 trong `EXPERIMENT_PROTOCOL.md` |
| Gradient Sampled PKL rất nhỏ, log-prob tại vị trí chấm gần như không đổi (4.4) | Phong, Phước | Ghi vị trí và `old_logp` từng vị trí để kiểm giả thuyết. Cân nhắc tăng K trong giới hạn VRAM còn khoảng 4,7 GiB |
| GradScaler bỏ bước có gradient NaN ở mean-field (1/6 bước) | Phước | Báo cáo số bước bị bỏ. Có thể thử `init_scale` nhỏ hơn 65536 |
| Chưa kiểm khôi phục GradScaler và lịch lr (5.2) | Phước | Thêm test CPU: khôi phục ngay sau một bước bị bỏ qua và trong warmup |
| Test của Phước kiểm `mean_ratio` ≠ 1 sau cập nhật (`test_phuoc_integration.py:203`, `test_phuoc_trainer.py:169`, `places=4`) | Phước | Trên GPU, ratio ở μ1 của Sampled PKL lệch khỏi 1 tối đa khoảng 7e-6, có bước bằng đúng 1,0 (prompt 8). Nên kiểm Δ trọng số thay vì ratio |
| Bộ chấm chặt: đáp án đúng kèm chữ trong `<answer>` nhận reward 0 (4.4, prompt 3) | Kiệt, Phước | Quyết định giữ hay nới. Nếu nới, đổi cả reward lẫn evaluator |
| Token kết thúc nằm ngoài mask của mean-field, khác d1 (2.4); độ dài nội dung gần như cố định (4.4) | Phước, Phong | Chốt cách xử lý token kết thúc trước khi train |
| Không tất định đến từng bit (5.2) | Cả nhóm | Ghi vào báo cáo. So sánh dùng nhiều prompt, không dựa vào một lượt |
| Cờ `hit_length_budget` không đo được việc bị cắt (4.4) | Thi | Đổi định nghĩa hoặc bỏ trong `generation.py` |
| Manifest dữ liệu ghi revision Hugging Face nhưng nguồn là GitHub (2.3) | Kiệt | Ghi commit GitHub `3101c7d…` vào `dataset_commit` |
| Thời gian sinh chậm hơn E3 18–19% (mục 3) | Thi | Chưa ảnh hưởng ước ngân sách. Đo lặp nếu cần |

---

## 8. Chạy lại

**Test CPU** (PowerShell, từ gốc repo):

```powershell
$env:PYTHONPATH = "src"
.venv\Scripts\python -m unittest discover -s tests -p "test_thi_*.py"
```

**Notebook trên Kaggle** (GPU T4 × 2, bật Internet):

1. Import [`notebooks/verification/verify_e5_and_resume.ipynb`](../../notebooks/verification/verify_e5_and_resume.ipynb).
2. Trong ô `CONFIG`, đặt:
   - `mode`: `"full"` chạy E5 hai nhánh song song rồi phép thử resume; `"resume_only"` chỉ chạy phép thử resume.
   - `kaggle_gpu_quota`: quota đã dùng trong tuần.
   - `team_repo_ref`: nhánh code cần kiểm, hiện là `phuoc/feature/e5-integration`.
3. Save & Run All, rồi tải `phase2_e5_results.zip` trong Output.

Notebook tự tải và kiểm SHA-256 của GSM8K, chạy `scripts/train.py --config configs/e5.yaml --estimator {sampled_pkl|mean_field}`, chấm theo mục 4.1 và đóng gói kết quả.

**Runtime check:** [`notebooks/verification/verify_runtime_t4.ipynb`](../../notebooks/verification/verify_runtime_t4.ipynb), đặt `mode = "runtime_check"`.
