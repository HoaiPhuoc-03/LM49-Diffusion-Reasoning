# 05 – Feasibility Report (GĐ1)

Người viết: Thi. Cập nhật: 11/12/2026. Trạng thái: E1, E2, E3 đã chạy (bản rút gọn 10 câu dev); E0, E4–E6 chưa làm.

Câu hỏi của báo cáo: **với GPU miễn phí của nhóm, có chạy nổi LLaDA-8B + diffu-GRPO/PKL không, và ở cấu hình nào?**

Khảo sát nền (bài báo, code d1, LLaDA, ước tính bộ nhớ và FLOP): [03_TECHNICAL_SURVEY.md](03_TECHNICAL_SURVEY.md). Báo cáo này chỉ ghi **số đo thật**; phần chưa đo ghi TODO kèm lý do.

**Nguồn số đo:** notebook `poc/notebooks/poc_gpu_llada.ipynb` (commit `1cf7b9c`) chạy trên Kaggle lúc 2026-12-10T23:38Z–23:58Z (06:38–06:58 ngày 11/12 giờ Việt Nam). Bản notebook đã chạy, kèm toàn bộ output, lưu ở [`poc/evidence/poc_gpu_llada_run_20261210T2338Z.ipynb`](../../poc/evidence/poc_gpu_llada_run_20261210T2338Z.ipynb). Gói `poc_results.zip` (các file `evidence/*.json` và lời giải từng câu) **bị mất** do phiên Kaggle bị dừng trước khi tải về. Vì vậy mọi số dưới đây lấy từ output in dưới các ô, và không có văn bản lời giải ngoài câu smoke.

---

## 0. Tóm tắt

| PoC | Câu hỏi | Trạng thái | Kết quả chính |
|---|---|---|---|
| E0 | Tokenizer với chữ Hán giữa kỳ; độ dài prompt GSM8K; `vi_gsm8k` | Chưa chạy | TODO |
| E1 | Môi trường Kaggle | **Xong** | 2× T4 15,6 GB, không có bf16 gốc; Python 3.13, torch 2.11 + CUDA 13.0 |
| E2 | Load 8B 4-bit NF4; gắn LoRA đúng cấu hình d1 | **Xong** | VRAM sau load **5,67 GB**; LoRA d1 r = 32 chỉ gắn vào **q, k, v, up** → **41.943.040** tham số |
| E3 | Sinh lời giải GSM8K (10 câu dev) | **Xong** | **29,6 s/câu** (gen 128) và **73,0 s/câu** (gen 256, cấu hình d1); không NaN; VRAM đỉnh ≤ 6,22 GB |
| E4 | 1 bước cập nhật thật bằng trainer d1 | Chưa làm | Cần patch d1 (bf16 → fp16) |
| E5 | Chi phí PKL-U / PKL k vị trí | Chưa làm | Chờ E4 |
| E6 | Model nhỏ dự phòng | Không cần ở bước này | 8B load và sinh được |

**Kết luận:**
- **LLaDA-8B-Instruct chạy được trên 1 GPU T4 của Kaggle** (4-bit NF4, fp16): load, forward và sinh lời giải đều ổn định, không NaN, chỉ dùng tối đa 6,2 GB trong 15,6 GB VRAM.
- **Chi phí sinh là nút thắt chính.** Đánh giá toàn bộ GSM8K test (1.319 câu) theo cấu hình d1 (gen 256) mất ≈ **26,8 giờ GPU**, gần hết quota 30 giờ/tuần của một tài khoản. Với gen 128 thì mất ≈ 10,8 giờ.
- Theo quy tắc quyết định của kế hoạch PoC: 8B load và sinh được, không NaN → bước tiếp theo là **E4 trên 8B**, không chuyển sang model nhỏ.

---

## 1. Môi trường (E1) [Đo]

| Mục | Giá trị |
|---|---|
| GPU | 2× Tesla T4, 15,64 GB mỗi GPU (`nvidia-smi`: 15360 MiB), compute capability 7.5, driver 580.178.04 |
| bf16 gốc | **Không** (capability < 8.0). `torch.cuda.is_bf16_supported()` vẫn trả về True do tính cả giả lập, nên không dùng được hàm này để kiểm |
| Python / OS | 3.13.16; Linux 6.18, glibc 2.39 |
| torch | 2.11.0 + CUDA 13.0 (bản sẵn của Kaggle, không cài lại) |
| Thư viện thực tế | transformers 4.49.0, peft 0.15.1, accelerate 1.4.0 (theo `env.yml` d1); **bitsandbytes 0.50.2** (d1 ghim 0.45.3, xem mục 2); datasets 4.8.5, numpy 2.1.3 (sẵn của Kaggle) |
| d1 | clone đúng commit `faf85d6dcea40477c722c467023c73b08a46cb82` |
| Model | `GSAI-ML/LLaDA-8B-Instruct`, revision `08b83a6feb34df1a6011b80c3c00c7563e963b07` |
| Quota GPU | **30 giờ/tuần** (trang quota tài khoản, 09/12/2026). Đã dùng 2 giờ 13 phút trước lượt chạy này |

So với môi trường d1 (Python 3.10, torch 2.6.0), Kaggle lệch cả Python lẫn torch/CUDA. Đây là rủi ro tái lập cần ghi trong báo cáo cuối.

---

## 2. Sự cố môi trường và cách xử lý [Đo]

| # | Hiện tượng | Nguyên nhân | Xử lý (đã đưa vào notebook) |
|---|---|---|---|
| 1 | E2a lỗi khi load: `libbitsandbytes_cpu.so: undefined symbol: cquantize_blockwise_fp16_nf4` | bitsandbytes 0.45.3 (bản d1 ghim) **không có bản dựng cho CUDA 13.0**, nên tự chuyển sang thư viện CPU. Import vẫn thành công, chỉ lộ lỗi khi lượng tử hóa | Ô cài đặt kiểm tra bằng **một phép lượng tử hóa 4-bit NF4 thật trên GPU**, không chỉ import. Kiểm tra hỏng thì tự nâng bitsandbytes |
| 2 | Sau khi nâng: transformers không import được (`huggingface-hub>=0.26.0,<1.0 is required ... found 2.6.0`) | Lệnh dự phòng ban đầu nâng cả `datasets`, kéo theo huggingface-hub 2.6.0 | Chỉ nâng riêng bitsandbytes với `--no-deps`. Môi trường đã hỏng thì phải mở phiên Kaggle mới (restart kernel không gỡ được gói đã cài) |
| 3 | Sau sửa: kiểm tra ra `bnb 0.50.2` – `bnb 4-bit quantization on GPU: OK` | — | **Dùng bitsandbytes 0.50.2** |
| 4 | Pip báo xung đột với gradio, diffusers, litellm, bigframes, cudf | Gói cài sẵn của Kaggle | Không ảnh hưởng: notebook không dùng các gói này |
| 5 | Log in `Could not find cuda drivers on your machine, GPU will not be used` | Thông báo của TensorFlow khi import | Không ảnh hưởng: torch nhận đủ 2 GPU |

Quan sát về cách dùng Kaggle:
- Phiên tương tác hiện hộp "Are you still there?" sau **40 phút** không thao tác. Phải có người bấm giữ phiên trong các lượt chạy dài; một lượt chạy ban đêm đã mất vì lý do này.
- Một lượt chạy nền (Save Version, GPU T4 x2) đứng ở trạng thái **Queued** khoảng 1 giờ mà chưa bắt đầu, nên đã hủy. Chưa rõ nguyên nhân.
- **Dừng phiên là mất `/kaggle/working`.** Phải tải kết quả trước khi bấm Stop session (lượt này đã mất `poc_results.zip`, chỉ còn output trong notebook).

---

## 3. E2 – Load 8B 4-bit và gắn LoRA [Đo]

### 3.1. Load (E2a)

| Số đo | Kết quả | Kỳ vọng trong 03 |
|---|---|---|
| Compute dtype | fp16 (tự chọn vì không có bf16 gốc) | fp16 |
| Thời gian tải trọng số (16 file, ≈ 16 GB) | 60,2 s | — |
| Thời gian load lên GPU | 61,5 s | — |
| VRAM sau load | **5,673 GB** allocated (max 5,782 GB; `nvidia-smi` 5817 MiB) | ~4,8–5,6 GB |
| Số lớp `Linear4bit` | 224 (= 32 lớp × 7) | — |
| Lớp **không** bị lượng tử hóa | `model.transformer.ff_out` (lớp đầu ra 4096 → 126.464) | Có thể |
| Embedding | 517.996.544 tham số (126.464 × 4096), giữ 16-bit | — |
| `forward` nhận `position_ids` | **Không** (cả `LLaDAModelLM` và `LLaDAModel`); có `attention_bias` | Không |
| Logits probe (fp16) | hữu hạn, shape [1, 13, 126464] | — |
| Tokenizer | mask `<\|mdm_mask\|>`; stop `<\|endoftext\|>`, `<\|eot_id\|>`; pad = eos = `<\|endoftext\|>` | — |

VRAM cao hơn ước tính một chút vì cả embedding lẫn lớp đầu ra giữ 16-bit (≈ 2 × 0,52 tỉ tham số ≈ 2,1 GB).

Xác nhận cho thiết kế PKL: forward **không nhận `position_ids`**, nên mẹo gộp 1 lượt của PADRE (§4.4) bắt buộc phải sửa `modeling_llada.py` (03 mục 3).

### 3.2. Gắn LoRA (E2b, `LoraConfig` của d1, r = 32, α = 64)

| Số đo | Kết quả |
|---|---|
| `print_trainable_parameters()` | `trainable params: 41,943,040 \|\| all params: 8,057,524,224 \|\| trainable%: 0.5205` |
| Module được gắn | **q_proj, k_proj, v_proj, up_proj** (128 module) |
| Tên trong `target_modules` của d1 không tồn tại ở LLaDA | `o_proj`, `down_proj`, `gate_proj` |
| dtype tham số LoRA | fp32 |
| VRAM sau gắn LoRA | 5,871 GB |

Số tham số khớp đúng công thức 1,31 triệu × r trong 03 (40.960 × 32 lớp × 32 = 41.943.040). Như vậy **d1 trên LLaDA chỉ tinh chỉnh q, k, v, up**, không đụng `attn_out`, `ff_proj`, `ff_out`.

Đếm giải tích (không gắn) cho các phương án:

| Danh sách module | r = 32 | r = 128 |
|---|---|---|
| d1 (thực tế q, k, v, up) | 41.943.040 | 167.772.160 |
| Đúng tên LLaDA (q, k, v, `attn_out`, `ff_proj`, `up_proj`, `ff_out`) | 88.064.000 | 352.256.000 |

Lưu ý: danh sách đúng tên LLaDA khớp **cả lớp đầu ra** `model.transformer.ff_out` (vì PEFT so theo hậu tố tên). Nếu nhóm chọn sửa `target_modules`, phải loại lớp này ra, nếu không LoRA sẽ gắn lên lớp đầu ra 126.464 chiều.

---

## 4. E3 – Sinh lời giải GSM8K [Đo]

Thiết lập:
- **10 câu dev** lấy ngẫu nhiên (seed 42) từ **train** của `openai/gsm8k` (chỉ số: 642, 666, 703, 1505, 3233, 3277, 4887, 5210, 5777, 6412); không dùng test.
- Bản rút gọn vì thiếu thời gian: `n_dev = 10`, `max_seconds_per_config = 900`. Cả hai cấu hình đều chạy đủ 10 câu, không chạm giới hạn thời gian.
- Prompt và hàm sinh giống bước đánh giá của d1: 0-shot + `<reasoning>`, low-confidence remasking, temperature 0, batch 1, GPU 0.

| Cấu hình (gen / steps / block) | Số câu | giây/câu (TB / trung vị / max) | Giờ GPU ước tính cho 1.319 câu test | Bị cắt | Lỗi định dạng | Logits hữu hạn | Đúng (Wilson 95%) | Token sinh hiệu dụng (TB) | VRAM đỉnh (allocated / reserved) |
|---|---|---|---|---|---|---|---|---|---|
| 128 / 64 / 32 | 10 | **29,55** / 30,26 / 31,46 | **10,8** | 0% | 10% | Có | 10/10 [0,72; 1,00] | 114,0 | 6,06 / 6,68 GB |
| 256 / 128 / 32 (cấu hình d1) | 10 | **73,02** / 74,22 / 76,40 | **26,8** | 0% | 30% | Có | 10/10 [0,72; 1,00] | 221,3 | 6,22 / 7,51 GB |

Ghi chú:
- Prompt dài nhất 166 token, dưới giới hạn `max_prompt_length = 200` của d1 (trên 10 câu này; E0 sẽ đo trên toàn bộ train).
- "Lỗi định dạng" = model đã dừng (có token kết thúc) nhưng không có `</answer>`. Tỉ lệ này cao hơn ở gen 256, dù vẫn có `\boxed{}` trong 100% câu. Do mất file lời giải, chưa xem được cụ thể các câu lỗi.
- 10/10 đúng trên 10 câu chỉ cho biết model gốc giải được GSM8K. Sai số rất lớn (Wilson 95%: 72–100%), **không dùng để so sánh**. Bài báo báo cáo 78,3% trên test.
- Cột "Đúng" dùng parser của d1, giữ nguyên để so sánh công bằng. Parser này chấm sai vài dạng (`\boxed{1,000}` → 1.0, `\boxed{\frac{1}{2}}` → 1.0).
- Thời gian mỗi bước khử nhiễu: ≈ 0,46 s (gen 128) và ≈ 0,57 s (gen 256). Ví dụ câu smoke (dev 642) trả lời đúng định dạng `<reasoning> … </reasoning><answer>\boxed{15}</answer>`.

---

## 5. Bảng khả thi

| Hạng mục | Khả thi? | Căn cứ |
|---|---|---|
| Load + sinh với LLaDA-8B trên 1 T4 (4-bit NF4, fp16) | **Có** | E2a, E3: ≤ 6,2 GB VRAM, không NaN |
| Dùng nguyên môi trường `env.yml` của d1 | **Không** | Mục 2 #1; phải dùng bitsandbytes 0.50.2 |
| bf16 như d1 | **Không** trên T4 → phải dùng fp16, sửa `diffu_grpo_train.py` dòng 82, 89 | E1; 03 mục 2.2 |
| LoRA r = 32 theo d1 | **Có** về bộ nhớ tham số (41,9 triệu tham số, +0,2 GB) | E2b |
| Full fine-tune 8B | **Không** | 03 mục 5.2 (> 140 GB) |
| Đánh giá toàn bộ GSM8K test, gen 256 | **Rất tốn**: ≈ 26,8 giờ GPU, gần hết 30 giờ/tuần của 1 tài khoản | E3 |
| Đánh giá toàn bộ GSM8K test, gen 128 | Tốn: ≈ 10,8 giờ GPU | E3 |
| Huấn luyện diffu-GRPO / PKL | **Chưa kết luận** – cần E4 (bước cập nhật thật, VRAM pha log-prob, GradScaler fp16) | — |
| Dùng GPU thứ hai của Kaggle | Không, nếu không sửa code (trainer d1 chạy 1 tiến trình). Có thể dùng để **chạy đánh giá song song** (2 tiến trình, mỗi GPU một nửa tập test) – chưa thử | — |

**Hệ quả cho thiết kế (đề xuất cho Master Design):**
1. **Đánh giá:** không đủ quota để đánh giá toàn bộ test nhiều lần ở gen 256. Đề xuất: đánh giá trên **tập test con cố định** (ví dụ 200–300 câu, seed cố định, công bố ID) kèm khoảng tin cậy bootstrap, hoặc dùng gen 128. Mỗi 100 câu ở gen 256 tốn ≈ 2 giờ GPU.
2. **Huấn luyện:** chỉ riêng bước sinh G lời giải đã tốn khoảng G × 73 s/prompt ở gen 256, batch 1 (G = 6 → ≈ 7,3 phút/prompt, chưa tính log-prob và cập nhật) [Ước tính từ số đo E3]. Với 30 giờ/tuần, số prompt huấn luyện được chỉ ở mức **vài trăm**. Cần gen 128, G nhỏ, hoặc gộp nhiều lời giải vào 1 batch (chưa đo).
3. Ngân sách này ở vùng "FLOP rất thấp" của Hình 4 PADRE, nơi d1 tốt hơn PKL. Câu hỏi nghiên cứu "PKL vs diffu-GRPO ở ngân sách nhỏ" là phù hợp.

---

## 6. Ngân sách GPU

| Mục | Giá trị |
|---|---|
| Quota 1 tài khoản | 30 giờ/tuần [Đo] |
| Đã dùng trước lượt chạy chính | 2 giờ 13 phút (gồm các lượt lỗi ở mục 2) |
| Lượt chạy chính (E1–E3 rút gọn, E2b) | ≈ 20 phút tính toán (23:38–23:58Z); E3 riêng 1.058 s |
| Tổng quota đã dùng tới 11/12 | TODO: đọc trên trang quota (gồm cả thời gian phiên mở chờ) |
| Số tài khoản GPU của nhóm | TODO: chờ nhóm trả lời |

---

## 7. Cách tái lập

1. Notebook: `poc/notebooks/poc_gpu_llada.ipynb`, commit `1cf7b9c`. Chỉ sửa ô `CONFIG`.
2. Kaggle: Accelerator **GPU T4 x2**, Internet **On**; tài khoản đã xác minh số điện thoại. Không cần token Hugging Face.
3. Trong `CONFIG`: điền `team_repo_commit`, `kaggle_gpu_quota`; lượt trong báo cáo này dùng `n_dev = 10`, `max_seconds_per_config = 900`, `smoke_only = False`.
4. Run All; trong lúc chạy bấm "Continue editing" khi Kaggle hỏi.
5. **Tải `/kaggle/working/poc_results.zip` trước khi Stop session.** Bản tóm tắt (`evidence/*.json`) commit vào `poc/evidence/`; bản đầy đủ đưa lên Drive `large_outputs/poc/`.

Thành phần cố định: seed 42; model revision `08b83a6`; d1 commit `faf85d6`; chỉ số câu dev ghi ở mục 4.

---

## 8. Chưa xác minh

| Mục | Lý do chưa có |
|---|---|
| E4 – bước cập nhật thật (VRAM pha log-prob μ × G, GradScaler fp16, thời gian/bước) | Chưa viết patch d1 (bf16 → fp16); việc tiếp theo |
| E5 – chi phí PKL-U / PKL k vị trí | Cần E4 |
| E0 – tokenizer với chữ Hán, phân bố độ dài prompt toàn train, `vi_gsm8k` | Chưa chạy (việc CPU) |
| E3 với 20 câu và file lời giải đầy đủ | Lượt rút gọn 10 câu; `poc_results.zip` bị mất, chỉ còn output notebook |
| Sinh theo batch > 1 có nhanh hơn không | Chưa đo (`gen_batch_size = 1`) |
| Đánh giá song song trên 2 GPU | Chưa thử |
| Giới hạn thời lượng phiên Kaggle (12 giờ) | Chưa kiểm trong tài liệu Kaggle |
