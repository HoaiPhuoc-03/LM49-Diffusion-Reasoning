# 05 – Feasibility Report (GĐ1)

Người viết: Thi. Cập nhật: 11/12/2026. Trạng thái: E0 (CPU), E1, E2, E3 (20 câu dev), E4 (2 lượt) đã chạy; E5, E6 chưa làm.

Câu hỏi của báo cáo: **với GPU miễn phí của nhóm, có chạy nổi LLaDA-8B + diffu-GRPO/PKL không, và ở cấu hình nào?**

Khảo sát nền (bài báo, code d1, LLaDA, ước tính bộ nhớ và FLOP): [03_TECHNICAL_SURVEY.md](03_TECHNICAL_SURVEY.md). Báo cáo này chỉ ghi **số đo thật**; phần chưa đo ghi TODO kèm lý do.

**Nguồn số đo:** notebook `poc/notebooks/poc_gpu_llada.ipynb` (commit `1cf7b9c`), chạy 2 lượt trên Kaggle, cùng code, cùng cấu hình sinh:

| Lượt | Thời gian (UTC) | Câu dev | Bằng chứng |
|---|---|---|---|
| **Chính** (`20261211T005306Z`) | 2026-12-11 00:53–01:30 (07:53–08:30 giờ Việt Nam) | 20 | [`poc/evidence/run_20261211T0053Z/`](../../poc/evidence/run_20261211T0053Z/): `poc_gpu_result.json`, `evidence/*.json`, log `.txt` và **lời giải từng câu** (`e3_generations_*.json`) |
| Rút gọn (trước đó) | 2026-12-10 23:38–23:58 | 10 | [`poc/evidence/poc_gpu_llada_run_20261210T2338Z.ipynb`](../../poc/evidence/poc_gpu_llada_run_20261210T2338Z.ipynb) (chỉ output notebook; `poc_results.zip` bị mất vì dừng phiên trước khi tải) |

Mọi số trong báo cáo lấy từ **lượt chính**, trừ chỗ ghi rõ "lượt rút gọn". Hai lượt dùng **hai tập câu dev khác nhau, không trùng câu nào** (xem mục 4), nên độ chính xác của hai lượt không so trực tiếp được.

---

## 0. Tóm tắt

| PoC | Câu hỏi | Trạng thái | Kết quả chính |
|---|---|---|---|
| E0 | Tokenizer với chữ Hán giữa kỳ; độ dài prompt GSM8K; `vi_gsm8k` | **Xong** (CPU) | 77,1% lượt chữ Hán là 1 token, giải mã đúng 100%; prompt vượt 200 token: 0,15% (GSM8K) và **40,6%** (`vi_gsm8k`) |
| E1 | Môi trường Kaggle | **Xong** | 2× T4 15,6 GB, không có bf16 gốc; Python 3.13, torch 2.11 + CUDA 13.0 |
| E2 | Load 8B 4-bit NF4; gắn LoRA đúng cấu hình d1 | **Xong** | VRAM sau load **5,67 GB**; LoRA d1 r = 32 chỉ gắn vào **q, k, v, up** → **41.943.040** tham số |
| E3 | Sinh lời giải GSM8K (20 câu dev) | **Xong** | **30,2 s/câu** (gen 128, đúng 14/20) và **74,4 s/câu** (gen 256, cấu hình d1, đúng 17/20); không NaN; VRAM đỉnh ≤ 6,28 GB |
| E4 | Vài bước cập nhật thật bằng trainer d1 | **Xong** (2 lượt) | **Huấn luyện được trên 1 T4** khi sinh từng lời giải: G ≤ 4 ở gen 128 hoặc G = 2 ở gen 256, VRAM đỉnh ≤ 12,9 GiB, không NaN. **G = 6 (d1) bị OOM.** Cần patch d1 (fp16, lỗi seed trên Python ≥ 3.11) |
| E5 | Chi phí PKL-U / PKL k vị trí | Chưa làm | Chờ E4 |
| E6 | Model nhỏ dự phòng | Không cần ở bước này | 8B load và sinh được |

**Kết luận:**
- **LLaDA-8B-Instruct chạy được trên 1 GPU T4 của Kaggle** (4-bit NF4, fp16): load, forward và sinh lời giải đều ổn định, không NaN, chỉ dùng tối đa 6,3 GB trong 15,6 GB VRAM.
- **Chi phí sinh là nút thắt chính.** Đánh giá toàn bộ GSM8K test (1.319 câu) theo cấu hình d1 (gen 256) mất ≈ **27,3 giờ GPU**, gần hết quota 30 giờ/tuần của một tài khoản. Với gen 128 thì mất ≈ 11,1 giờ.
- **Gen 128 rẻ hơn 2,5 lần nhưng có dấu hiệu làm giảm chất lượng:** 18/20 lời giải dùng hết ngân sách 128 token, lỗi định dạng 40% (gen 256: 15%), đúng 14/20 so với 17/20. Mẫu 20 câu quá nhỏ để kết luận chắc (mục 4.2).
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
| Quota GPU | **30 giờ/tuần** (trang quota tài khoản, 09/12/2026). Đã dùng 2 giờ 13 phút trước lượt rút gọn và **4 giờ 46 phút trước lượt chính** (ghi trong `CONFIG.kaggle_gpu_quota`) |

So với môi trường d1 (Python 3.10, torch 2.6.0), Kaggle lệch cả Python lẫn torch/CUDA. Đây là rủi ro tái lập cần ghi trong báo cáo cuối.

---

## 2. Sự cố môi trường và cách xử lý [Đo]

| # | Hiện tượng | Nguyên nhân | Xử lý (đã đưa vào notebook) |
|---|---|---|---|
| 1 | E2a lỗi khi load: `libbitsandbytes_cpu.so: undefined symbol: cquantize_blockwise_fp16_nf4` | bitsandbytes 0.45.3 (bản d1 ghim) **không có bản dựng cho CUDA 13.0**, nên tự chuyển sang thư viện CPU. Import vẫn thành công, chỉ lộ lỗi khi lượng tử hóa | Ô cài đặt kiểm tra bằng **một phép lượng tử hóa 4-bit NF4 thật trên GPU**, không chỉ import. Kiểm tra hỏng thì tự nâng bitsandbytes |
| 2 | Sau khi nâng: transformers không import được (`huggingface-hub>=0.26.0,<1.0 is required ... found 2.6.0`) | Lệnh dự phòng ban đầu nâng cả `datasets`, kéo theo huggingface-hub 2.6.0 | Chỉ nâng riêng bitsandbytes với `--no-deps`. Môi trường đã hỏng thì phải mở phiên Kaggle mới (restart kernel không gỡ được gói đã cài) |
| 3 | Sau sửa: kiểm tra ra `bnb 0.50.2` – `bnb 4-bit quantization on GPU: OK` | — | **Dùng bitsandbytes 0.50.2**. Ở lượt chính, nhánh dự phòng tự kích hoạt và qua kiểm tra ngay, không cần thao tác tay (`install.steps` trong `poc_gpu_result.json`) |
| 4 | Pip báo xung đột với gradio, diffusers, litellm, bigframes, cudf | Gói cài sẵn của Kaggle | Không ảnh hưởng: notebook không dùng các gói này |
| 5 | Log in `Could not find cuda drivers on your machine, GPU will not be used` | Thông báo của TensorFlow khi import | Không ảnh hưởng: torch nhận đủ 2 GPU |

Quan sát về cách dùng Kaggle:
- Phiên tương tác hiện hộp "Are you still there?" sau **40 phút** không thao tác. Phải có người bấm giữ phiên trong các lượt chạy dài; một lượt chạy ban đêm đã mất vì lý do này.
- Một lượt chạy nền (Save Version, GPU T4 x2) đứng ở trạng thái **Queued** khoảng 1 giờ mà chưa bắt đầu, nên đã hủy. Chưa rõ nguyên nhân.
- **Dừng phiên là mất `/kaggle/working`.** Phải tải kết quả trước khi bấm Stop session (lượt rút gọn đã mất `poc_results.zip`, chỉ còn output trong notebook).

---

## 3. E2 – Load 8B 4-bit và gắn LoRA [Đo]

### 3.1. Load (E2a)

| Số đo | Kết quả | Kỳ vọng trong 03 |
|---|---|---|
| Compute dtype | fp16 (tự chọn vì không có bf16 gốc) | fp16 |
| Thời gian tải trọng số (16 file, ≈ 16 GB) | 73,0 s (lượt rút gọn: 60,2 s) | — |
| Thời gian load lên GPU | 55,8 s (lượt rút gọn: 61,5 s) | — |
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
- **20 câu dev** lấy ngẫu nhiên (seed 42) từ **train** của `openai/gsm8k` (7.473 câu); không dùng test. Chỉ số: 641, 665, 702, 957, 1503, 3229, 3272, 3365, 3833, 3929, 4880, 5203, 5358, 5493, 5683, 5769, 5871, 6274, 6404, 7283.
- `n_dev = 20`, `max_seconds_per_config = 3600`. Cả hai cấu hình chạy đủ 20 câu, không chạm giới hạn thời gian. Toàn bộ E3 (smoke + 2 cấu hình) mất 2.123 s.
- Prompt và hàm sinh giống bước đánh giá của d1: 0-shot + `<reasoning>`, low-confidence remasking, temperature 0, batch 1, GPU 0.
- Câu smoke (dev 641, gen 128): 27,2 s, đúng (`\boxed{100}`), đủ thẻ `<answer> … </answer>`.

### 4.1. Kết quả

| Cấu hình (gen / steps / block) | Số câu | giây/câu (TB / trung vị / max) | Giờ GPU ước tính cho 1.319 câu test | Bị cắt | Lỗi định dạng | Có `\boxed{}` | Logits hữu hạn | Đúng (Wilson 95%) | Token sinh hiệu dụng (TB) | VRAM đỉnh (max allocated / reserved) |
|---|---|---|---|---|---|---|---|---|---|---|
| 128 / 64 / 32 | 20 | **30,18** / 30,53 / 31,89 | **11,1** | 0% | 40% | 100% | Có | 14/20 = 70% [0,48; 0,85] | 125,2 | 6,12 / 7,03 GB |
| 256 / 128 / 32 (cấu hình d1) | 20 | **74,39** / 74,52 / 80,81 | **27,3** | 0% | 15% | 95% | Có | 17/20 = 85% [0,64; 0,95] | 223,2 | 6,28 / 8,35 GB |
| *Lượt rút gọn, 128 / 64 / 32* | *10* | *29,55 / 30,26 / 31,46* | *10,8* | *0%* | *10%* | *100%* | *Có* | *10/10 [0,72; 1,00]* | *114,0* | *6,06 / 6,68 GB* |
| *Lượt rút gọn, 256 / 128 / 32* | *10* | *73,02 / 74,22 / 76,40* | *26,8* | *0%* | *30%* | *100%* | *Có* | *10/10 [0,72; 1,00]* | *221,3* | *6,22 / 7,51 GB* |

Lượt rút gọn dùng 10 câu dev khác (642, 666, 703, 1505, 3233, 3277, 4887, 5210, 5777, 6412), không trùng câu nào với lượt chính. Tốc độ hai lượt khớp nhau (lệch khoảng 2%), nên số giây/câu đủ tin để lập ngân sách.

Ghi chú:
- Prompt dài nhất 210 token (dev 6274), tính theo prompt **đánh giá** của d1. Trainer d1 cắt prompt huấn luyện từ bên trái, giữ 200 token cuối (`diffu_grpo_trainer.py` dòng 399–401). E0 đo theo đúng prompt **huấn luyện**: chỉ 11/7.473 câu train (0,15%) vượt 200 token, dev 6274 không nằm trong số đó (03 mục 8.1).
- Thời gian mỗi bước khử nhiễu: ≈ 0,47 s (gen 128) và ≈ 0,58 s (gen 256).
- Cột "Đúng" dùng parser của d1, giữ nguyên để so sánh công bằng. Parser này chấm sai vài dạng (`\boxed{1,000}` → 1.0, `\boxed{\frac{1}{2}}` → 1.0). Trong 40 lời giải của lượt chính không gặp dạng này.
- Bài báo báo cáo 78,3% cho LLaDA-8B-Instruct trên GSM8K test. 20 câu dev cho khoảng tin cậy rộng (± khoảng 20 điểm), **chỉ dùng để kiểm tra model chạy đúng, không dùng để so sánh với bài báo**.

### 4.2. Gen 128 so với gen 256 trên cùng 20 câu

| | gen 256 đúng | gen 256 sai |
|---|---|---|
| **gen 128 đúng** | 12 | 2 (dev 4880, 5493) |
| **gen 128 sai** | 5 (dev 665, 702, 3272, 6274, 6404) | 1 (dev 957) |

- Gen 256 đúng nhiều hơn 3 câu, nhưng chỉ có 7 cặp lệch. Kiểm định dấu chính xác hai phía cho p ≈ 0,45, nên **chưa đủ để kết luận** gen 128 kém hơn.
- Dấu hiệu gen 128 bị thiếu chỗ: "token sinh hiệu dụng" là vị trí của token dừng đầu tiên. Ở gen 128 có **18/20** lời giải dừng ở vị trí ≥ 126, tức dùng hết ngân sách; ở gen 256 là 13/20. Ví dụ một câu gen 128 sai còn gen 256 đúng, dev 3272: lời giải gen 128 tính "tiết kiệm 75 − 1 = 74 gallon/ngày", trong khi đúng phải là 75 − 15 (15 lần xả × 1 gallon).

### 4.3. Lỗi định dạng (xem trực tiếp file lời giải)

"Lỗi định dạng" = model đã dừng (có token kết thúc) nhưng không có `</answer>`. Không câu nào bị cắt giữa chừng và không còn token mask sót lại.

| Dạng lỗi | gen 128 (8 câu) | gen 256 (3 câu) |
|---|---|---|
| Không có thẻ `<answer>`; viết `\boxed{…}` ngay sau `</reasoning>` | 4 (1503, 3272, 5358, 5769) | 1 (641, thiếu cả `</reasoning>`) |
| Mở `<answer>` nhưng không đóng | 3 (702, 3365, 5493) | 2 (5203; 7283 thiếu cả `</reasoning>`) |
| Thẻ hỏng (`<>answer>`) | 1 (665) | 0 |

- Lỗi định dạng **không làm sai điểm**: parser của d1 lấy số trong `\boxed{}`. 5/8 câu lỗi ở gen 128 và 3/3 câu lỗi ở gen 256 vẫn đúng.
- Một câu gen 256 (dev 6404) đóng thẻ đầy đủ nhưng không có `\boxed{}` (`<answer>10</answer>`); parser vẫn lấy được 10.
- **Hệ quả cho huấn luyện:** các hàm thưởng định dạng XML của d1 (strict/soft format) sẽ chấm thấp các lời giải này. Ở gen 128, 40% lời giải mất điểm định dạng dù đáp án đúng. Đây là lý do thêm để không giảm độ dài sinh khi huấn luyện nếu giữ các hàm thưởng định dạng.

---

## 4b. E4 – Bước cập nhật diffu-GRPO thật [Đo]

**Nguồn:** `poc/notebooks/poc_gpu_e4.ipynb` (commit `527e482`), chạy bằng Save Version trên Kaggle lúc 2026-12-11T02:47–02:54Z. Bằng chứng: [`poc/evidence/e4_run_20261211T0247Z/`](../../poc/evidence/e4_run_20261211T0247Z/) (`e4_summary.json`, `poc_e4_result.json`, `runs/*.json` và log từng cấu hình).

Thiết lập:
- d1 `faf85d6` + `poc/patches/d1_kaggle_t4.patch`: fp16, `int(seed)`, tùy chọn chia nhỏ log-prob (lượt này không dùng tới). TRL đúng commit d1 ghim (`0.16.0.dev0`, `0f88c17`); bitsandbytes 0.50.2.
- Mỗi cấu hình chạy nguyên `diffu_grpo_train.main` của d1 với `slurm_scripts/train.yaml`, chỉ ghi đè: G, μ, độ dài sinh, số bước khử nhiễu, r, `--fp16 true --bf16 false`, `max_steps = 4`, `gradient_accumulation_steps = 1`. Mỗi cấu hình là một tiến trình riêng, chỉ thấy GPU 0.
- `generation_batch_size = G`, tức sinh cả G lời giải trong một lượt forward như d1. Sinh dùng temperature 0,9 (mặc định của `DiffuGRPOConfig`; `train.yaml` không đặt).
- Đơn vị bộ nhớ ở mục này là **GiB** (1024³ byte); T4 có 14,56 GiB (= 15,64 GB ở mục 1). VRAM sau khi load model là 5,28 GiB, khớp với 5,67 GB ở E2.

| Cấu hình (G / μ / gen / r) | Kết quả | VRAM đỉnh | Ghi chú |
|---|---|---|---|
| 2 / 2 / 128 / 32 | **Chạy đủ 4 bước, cập nhật thật** | **13,31 GiB** (pha sinh, bước 0); các bước không sinh: 9,24–9,36 GiB | Xem bảng dưới |
| 2 / 2 / 128 / 128 | OOM ở pha **sinh** của bước 2 | 14,00 GiB ở bước 0; lúc OOM đã dùng 14,10 GiB | 167.772.160 tham số LoRA; bước 0–1 chạy được |
| 4 / 2 / 128 / 32 | OOM ở pha **sinh** của bước 0 | Lúc OOM đã dùng 13,69 GiB (cần thêm 442 MiB) | — |
| Các cấu hình lớn hơn | Không chạy | — | Notebook dừng ở OOM đầu tiên với r = 32 |

Toàn bộ lưới mất 325 giây.

**Chi tiết cấu hình chạy được (G2, μ2, gen 128, r 32):**

| Bước | Có sinh? | Thời gian bước | Learning rate | GradScaler (trước → sau) | Bỏ qua? | grad_norm | max \|Δ\| LoRA |
|---|---|---|---|---|---|---|---|
| 0 | Có | 44,3 s | 0 | 65.536 → 32.768 | **Có** | NaN | 0 |
| 1 | Không | 1,4 s | 0 | 32.768 → 32.768 | Không | 4,70 | 0 |
| 2 | Có | 45,6 s | 3·10⁻⁶ | 32.768 → 32.768 | Không | 0,37 | 3,0·10⁻⁶ |
| 3 | Không | 1,4 s | 3·10⁻⁶ | 32.768 → 32.768 | Không | 0,22 | 3,0·10⁻⁶ |

- **Đạt tiêu chí "cập nhật thật"** ở bước 2 và 3: GradScaler không bỏ qua, grad_norm hữu hạn và > 0, loss hữu hạn, trọng số LoRA thay đổi.
- fp16 không gây NaN ở loss hay log-prob. Bước đầu bị GradScaler bỏ qua (gradient tràn ở scale 65.536), đúng như dự đoán trong kế hoạch. Từ bước 1 trở đi không bị bỏ qua nữa.
- Learning rate bằng 0 ở cả bước 0 và 1. Bước 0 là do warmup của d1; bước 1 nhiều khả năng vì scheduler không tăng bước khi bước tối ưu trước đó bị GradScaler bỏ qua. Vì vậy cần `max_steps ≥ 3` mới thấy trọng số đổi.
- Thời gian theo pha: sinh 2 lời giải 40,4 s và 41,7 s; log-prob không gradient (old + ref) 1,0–1,2 s mỗi lượt; forward có gradient 0,6 s; một bước không sinh 1,3–1,4 s. **Pha sinh chiếm 89% thời gian của 4 bước** (82,1 / 92,7 s).
- Mỗi prompt (G = 2, μ = 2, gen 128) tốn 46–47 s cho 2 lần cập nhật.
- Thưởng: nhóm 1 có thưởng đúng đáp án trung bình 1,0 (1/2 lời giải đúng), `int_reward` 0,25; nhóm 2 thưởng đúng đáp án = 0. Thưởng định dạng chặt (`strict_format`) = 0 ở cả 2 nhóm. Độ dài lời giải 128/128 token (chạm trần). Mới có 4 lời giải nên chưa kết luận được về tần suất lỗi `\boxed{}` (03 mục 2.2 #11).

**Nút thắt bộ nhớ là pha sinh, không phải pha log-prob như ước tính trong 03.** Sinh 2 lời giải một lượt làm VRAM tăng từ 5,47 lên 13,31 GiB (+7,8 GiB). Để so sánh, E3 sinh 1 lời giải (hàm sinh của bước đánh giá d1, temperature 0) chỉ dùng tối đa 6,12 GB. Giả thuyết, chưa kiểm chứng: hàm sinh của trainer lấy mẫu với temperature 0,9, nên mỗi bước khử nhiễu tạo nhiều tensor cỡ toàn bộ chuỗi × 126.464 từ vựng (nhiễu Gumbel, softmax).

### Lượt 2: sinh từng lời giải một

**Nguồn:** cùng notebook, commit `4c36d8f`, Save Version lúc 2026-12-11T03:16–03:36Z; lưới mất 1.065 s. Bằng chứng: [`poc/evidence/e4_run_20261211T0316Z/`](../../poc/evidence/e4_run_20261211T0316Z/).

Khác lượt 1 đúng một tham số: `generation_batch_size = 1`. Đây là tùy chọn có sẵn của d1, sinh G lời giải lần lượt thay vì cùng lúc, không đổi thuật toán.

| Cấu hình (G / μ / gen / r) | Kết quả | VRAM đỉnh (GiB) | Thời gian bước có sinh / không sinh | Giây / lời giải | Bước cập nhật thật |
|---|---|---|---|---|---|
| 2 / 2 / 128 / 32 | OK | 9,59 | 47,9–49,7 s / 1,1 s | 22,7 | 1, 2, 3 |
| 2 / 2 / 128 / **128** | OK | 11,23 | 49,8 s / 1,2 s | 23,1 | 1, 2, 3 |
| 2 / 2 / **256** / 32 | OK | 12,06 | 130,6–132,9 s / 1,8 s | 63,2 | 1, 2, 3 |
| **4** / 2 / 128 / 32 | OK | 12,89 | 101,0–104,7 s / 2,0–2,2 s | 24,1 | 2, 3 (bước 0 bị GradScaler bỏ qua) |
| **6** / 2 / 128 / 32 | OOM ở **forward có gradient** của bước 0, sau khi đã sinh xong 6 lời giải | lúc OOM đã dùng 13,98 | — | 24,4 | — |
| 6 / 4 / 256 / 32 | Không chạy (dừng ở OOM đầu tiên) | — | — | — | — |

- Sinh từng lời giải: pha sinh chỉ còn đỉnh 9,46 GiB, so với 13,31 GiB khi sinh 2 lời giải cùng lúc. Thời gian sinh 2 lời giải tăng từ 40–42 s lên khoảng 45 s (2 × 22,7 s). **Sinh gộp chỉ nhanh hơn khoảng 10% mà tốn thêm khoảng 3,9 GiB.**
- Khi đã sinh từng lời giải, giới hạn chuyển sang **pha huấn luyện** (forward có gradient + backward): VRAM đỉnh 9,6 GiB với G = 2 và 12,9 GiB với G = 4 ở gen 128, tức khoảng +1,65 GiB mỗi lời giải. Ngoại suy tuyến tính từ 2 điểm này, G = 6 cần khoảng 16,2 GiB, vượt 14,56 GiB, khớp với lần OOM đo được [Ước tính].
- Không có NaN ở loss, log-prob hay grad_norm, trừ bước bị GradScaler bỏ qua. Ở 3/4 cấu hình G = 2, GradScaler không bỏ qua bước nào.
- Thưởng (lượt 1 và 2): thưởng đúng đáp án khác 0 ở một số nhóm (ví dụ G = 4 nhóm đầu: 3/4 lời giải đúng), `int_reward` khác 0. Như vậy model có lúc ghi số trần trong `<answer>`, nên lỗi `\boxed{}` ở 03 mục 2.2 #11 không làm thưởng đúng đáp án luôn bằng 0. **Thưởng định dạng chặt (`strict_format`) bằng 0 ở mọi nhóm đã ghi.**

**Kết luận E4:** trên 1 T4 với trainer d1 + patch, sinh từng lời giải, LoRA r = 32:
- G ≤ 4 ở gen 128, hoặc G = 2 ở gen 256;
- r = 128 chạy được ở G = 2 gen 128.

Cấu hình gốc của d1 (G 6, gen 256, r 128) **không chạy được** nếu không giảm thêm bộ nhớ của pha huấn luyện, ví dụ bằng gradient checkpointing (chưa thử).

---

## 5. Bảng khả thi

| Hạng mục | Khả thi? | Căn cứ |
|---|---|---|
| Load + sinh với LLaDA-8B trên 1 T4 (4-bit NF4, fp16) | **Có** | E2a, E3: ≤ 6,3 GB VRAM (max allocated), không NaN |
| Dùng nguyên môi trường `env.yml` của d1 | **Không** | Mục 2 #1; phải dùng bitsandbytes 0.50.2 |
| bf16 như d1 | **Không** trên T4 → phải dùng fp16, sửa `diffu_grpo_train.py` dòng 82, 89 | E1; 03 mục 2.2 |
| LoRA r = 32 theo d1 | **Có** về bộ nhớ tham số (41,9 triệu tham số, +0,2 GB) | E2b |
| Full fine-tune 8B | **Không** | 03 mục 5.2 (> 140 GB) |
| Đánh giá toàn bộ GSM8K test, gen 256 | **Rất tốn**: ≈ 27,3 giờ GPU, gần hết 30 giờ/tuần của 1 tài khoản | E3 |
| Đánh giá toàn bộ GSM8K test, gen 128 | Tốn: ≈ 11,1 giờ GPU; có dấu hiệu giảm chất lượng (mục 4.2) | E3 |
| Huấn luyện diffu-GRPO bằng trainer d1 + patch, sinh từng lời giải (`generation_batch_size = 1`) | **Có** với G ≤ 4 (gen 128) hoặc G = 2 (gen 256); r = 128 chạy được ở G = 2 gen 128. Cập nhật thật, không NaN, VRAM đỉnh ≤ 12,9 / 14,56 GiB | E4 mục 4b |
| Như trên nhưng sinh cả nhóm một lượt (`generation_batch_size = G`, mặc định của d1) | Chỉ G = 2, r = 32 (13,3 GiB) | E4 lượt 1 |
| G = 6 (d1) trên 1 T4 | **Không**: OOM ở forward có gradient ngay cả khi sinh từng lời giải | E4 lượt 2 |
| Cấu hình gốc của d1 (G 6, μ 12, gen 256, r 128) trên 1 T4 | **Không**, trừ khi giảm thêm bộ nhớ pha huấn luyện (gradient checkpointing, chưa thử) | E4 |
| PKL | **Chưa kết luận** – cần E5 | — |
| Chạy trainer d1 trên Python 3.13 (Kaggle) | **Chỉ khi có patch**: `set_seed` nhận tensor bị Python ≥ 3.11 từ chối | Đọc code + thử trên Python 3.11 (03 mục 2.2 #10) |
| `max_prompt_length = 200` với GSM8K tiếng Anh | **Có**: 0,15% prompt bị cắt | E0 |
| Dùng `vi_gsm8k` với `max_prompt_length = 200` | **Không**: 40,6% prompt bị cắt mất phần đầu (gồm `SYSTEM_PROMPT`). Cần khoảng 320 token và lọc câu dịch hỏng | E0 |
| Nhiệm vụ phụ B (khôi phục chữ Hán bị che) về mặt tokenizer | **Có**: 77,1% lượt chữ là 1 token, không chữ nào giải mã sai; phải che theo chữ (1–3 token) và dùng `<\|mdm_mask\|>`, không dùng chuỗi `[MASK]` (3 token thường) | E0 |
| Dùng GPU thứ hai của Kaggle | Không, nếu không sửa code (trainer d1 chạy 1 tiến trình). Có thể dùng để **chạy đánh giá song song** (2 tiến trình, mỗi GPU một nửa tập test) – chưa thử | — |

**Hệ quả cho thiết kế (đề xuất cho Master Design):**
1. **Đánh giá:** không đủ quota để đánh giá toàn bộ test nhiều lần ở gen 256. Đề xuất: đánh giá trên **tập test con cố định** (ví dụ 200–300 câu, seed cố định, công bố ID) kèm khoảng tin cậy bootstrap, **giữ gen 256** như d1. Mỗi 100 câu ở gen 256 tốn ≈ 2,1 giờ GPU. Gen 128 chỉ nên dùng cho kiểm tra nhanh, không dùng cho số liệu báo cáo, vì 18/20 lời giải chạm trần độ dài (mục 4.2).
2. **Huấn luyện:** cấu hình khả thi trên 1 T4 là trainer d1 + patch, `generation_batch_size = 1`, LoRA r = 32 (hoặc 128 nếu G = 2), và **G = 4 gen 128** hoặc **G = 2 gen 256**. Không dùng được G = 6 như bài báo.
   - Thời gian đo được với μ = 2: G4 gen 128 ≈ 103–107 s/prompt; G2 gen 256 ≈ 132–135 s/prompt; G2 gen 128 ≈ 49–51 s/prompt (mỗi prompt gồm 1 bước có sinh + 1 bước dùng lại). Pha sinh chiếm 90–95% thời gian.
   - Với 30 giờ/tuần chỉ tính thời gian chạy, G4 gen 128 μ 2 xử lý được khoảng 1.000 prompt [Ước tính: 108.000 s / 105 s]. Thực tế ít hơn vì quota còn tính cả thời gian cài đặt và chờ (mục 6).
   - Bước dùng lại lời giải chỉ tốn 1–2 s, nên μ lớn hơn (d1 dùng 12) cho nhiều lần cập nhật hơn trên mỗi lần sinh. Bộ nhớ pha log-prob với μ × G chuỗi chưa đo; patch đã có `logps_chunk_size` để chia nhỏ nếu cần.
   - Gen 128 rẻ hơn khoảng 2,6 lần so với gen 256 ở G = 2, nhưng 18/20 lời giải chạm trần độ dài và 40% mất điểm thưởng định dạng (mục 4.2–4.3).
3. Ngân sách này ở vùng "FLOP rất thấp" của Hình 4 PADRE, nơi d1 tốt hơn PKL. Câu hỏi nghiên cứu "PKL vs diffu-GRPO ở ngân sách nhỏ" là phù hợp.

---

## 6. Ngân sách GPU

| Mục | Giá trị |
|---|---|
| Quota 1 tài khoản | 30 giờ/tuần [Đo] |
| Đã dùng trước lượt rút gọn | 2 giờ 13 phút (gồm các lượt lỗi ở mục 2) |
| Lượt rút gọn (10 câu) | ≈ 20 phút tính toán (23:38–23:58Z); E3 riêng 1.058 s |
| Đã dùng trước lượt chính | 4 giờ 46 phút (ghi trong `CONFIG`; gồm thời gian phiên mở chờ và lượt chạy đêm bị mất) |
| Lượt chính (20 câu) | ≈ 38 phút tính toán (00:53–01:30Z), chưa tính cài đặt; E2a 135 s, E3 2.123 s |
| Tổng quota đã dùng sau lượt chính | **5 giờ 51 phút** (trang quota, 11/12/2026); còn ≈ 24 giờ trong tuần |
| Quota tính cho lượt chính | ≈ 1 giờ 05 phút (4:46 → 5:51), so với ≈ 38 phút tính toán: phần chênh (≈ 70%) là thời gian cài đặt và phiên mở chờ tải kết quả. Khi lập ngân sách cần tính cả phần này, không chỉ thời gian tính toán |
| E4 lượt 1 (Save Version) | 6:06 → 6:14 trước lượt 2, tức **khoảng 8 phút quota**; lưới cấu hình 325 s (02:47–02:54Z) |
| E4 lượt 2 (Save Version) | 6:14 → **6:34** (trang quota, 11/12/2026), tức **khoảng 20 phút quota**; lưới cấu hình 1.065 s (≈ 18 phút, 03:16–03:36Z). Còn ≈ 23 giờ 26 phút trong tuần |
| Số tài khoản GPU của nhóm | TODO: chờ nhóm trả lời |

---

## 7. Cách tái lập

1. Notebook: `poc/notebooks/poc_gpu_llada.ipynb`, commit `1cf7b9c`. Chỉ sửa ô `CONFIG`.
2. Kaggle: Accelerator **GPU T4 x2**, Internet **On**; tài khoản đã xác minh số điện thoại. Không cần token Hugging Face.
3. Trong `CONFIG`: điền `team_repo_commit`, `kaggle_gpu_quota`; lượt chính dùng `n_dev = 20`, `max_seconds_per_config = 3600`, `smoke_only = False` (lượt rút gọn: `n_dev = 10`, `max_seconds_per_config = 900`). Thời gian chạy ≈ 40 phút.
4. Run All; trong lúc chạy bấm "Continue editing" khi Kaggle hỏi.
5. **Tải `/kaggle/working/poc_results.zip` trước khi Stop session.** Nội dung gói của lượt chính (≈ 90 KB, gồm cả lời giải từng câu) commit vào `poc/evidence/run_20261211T0053Z/`.

Thành phần cố định: seed 42; model revision `08b83a6`; d1 commit `faf85d6`; chỉ số câu dev ghi ở mục 4.

E0 (CPU, ≈ 8 giây): `.venv/Scripts/python.exe poc/scripts/check_tokenizer_coverage.py --config configs/poc_cpu.json`. Cần file `data/raw/midterm/CV11_Data_batchD_v4.zip` (không commit); tokenizer, GSM8K và `vi_gsm8k` được tải theo commit ghi trong config. Test: `.venv/Scripts/python.exe -m unittest discover tests`.

E4: `poc/notebooks/poc_gpu_e4.ipynb`, cùng cách chạy như trên; tải `/kaggle/working/poc_e4_results.zip` trước khi Stop session. Chi tiết trong `poc/README.md`.

---

## 8. Chưa xác minh

| Mục | Lý do chưa có |
|---|---|
| G = 6 hoặc G = 4 gen 256 với gradient checkpointing | Chưa thử; cách duy nhất còn lại để gần cấu hình d1 trên T4 |
| Bộ nhớ pha log-prob khi μ lớn (μ × G chuỗi) | E4 chỉ chạy μ = 2 |
| Chi phí thời gian của huấn luyện dài (hàng trăm bước) | E4 chỉ chạy 4 bước mỗi cấu hình |
| Vì sao pha sinh của trainer tốn bộ nhớ hơn hàm sinh đánh giá nhiều như vậy | Mới có giả thuyết (temperature 0,9: nhiễu Gumbel và softmax trên toàn bộ từ vựng); chưa đo riêng |
| Thưởng đúng đáp án GSM8K của d1 có bằng 0 khi model viết `\boxed{}` không | Đọc code: so khớp nguyên chuỗi (03 mục 2.2 #11). E4 mới có 4 lời giải, chưa đủ để đếm tần suất |
| E5 – chi phí PKL-U / PKL k vị trí | Cần E4 |
| Chất lượng dịch `vi_gsm8k` qua 10 cặp mẫu | Số liệu tự động đã có (03 mục 8.1); Thi chưa đọc mẫu |
| Gen 128 có thật sự kém gen 256 không | 20 câu chỉ cho 7 cặp lệch (p ≈ 0,45); cần tập lớn hơn |
| Sinh theo batch > 1 có nhanh hơn không | Chưa đo (`gen_batch_size = 1`) |
| Đánh giá song song trên 2 GPU | Chưa thử |
| Giới hạn thời lượng phiên Kaggle (12 giờ) | Chưa kiểm trong tài liệu Kaggle |
