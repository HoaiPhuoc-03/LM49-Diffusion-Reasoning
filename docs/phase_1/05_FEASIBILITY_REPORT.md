# 05 – Feasibility Report (GĐ1)

Người viết: Thi. Cập nhật: 10/12/2026. Trạng thái: **bản nháp – E2/E3 đang chạy trên Kaggle, các ô TODO sẽ điền từ file kết quả.**

Câu hỏi của báo cáo: **với GPU miễn phí của nhóm, có chạy nổi LLaDA-8B + diffu-GRPO/PKL không, và ở cấu hình nào?**

Khảo sát nền (bài báo, code d1, LLaDA, ước tính bộ nhớ và FLOP): [03_TECHNICAL_SURVEY.md](03_TECHNICAL_SURVEY.md). Báo cáo này chỉ ghi **số đo thật**. Phần chưa đo ghi TODO kèm lý do, không ước lượng thay.

---

## 0. Tóm tắt

| PoC | Câu hỏi | Trạng thái | Kết quả chính |
|---|---|---|---|
| E0 | Tokenizer với chữ Hán giữa kỳ; độ dài prompt GSM8K; `vi_gsm8k` | Chưa chạy | TODO |
| E1 | Môi trường Kaggle | **Xong** | 2× T4 15,6 GB, không có bf16 gốc; Python 3.13, torch 2.11 + CUDA 13.0 (mục 1) |
| E2 | Load 8B 4-bit NF4; gắn LoRA đúng cấu hình d1 | Đang chạy | TODO. Đã biết: bitsandbytes 0.45.3 của d1 **không chạy được** trên Kaggle; 0.50.2 lượng tử hóa 4-bit trên GPU được (mục 2) |
| E3 | Sinh lời giải GSM8K, 20 câu dev | Đang chạy | TODO |
| E4 | 1 bước cập nhật thật bằng trainer d1 | Chưa làm | Cần patch d1 (bf16 → fp16), chờ E2/E3 |
| E5 | Chi phí PKL-U / PKL k vị trí | Chưa làm | Chờ E4 |
| E6 | Model nhỏ dự phòng | Chưa làm | Chỉ chạy nếu 8B không khả thi |

**Kết luận tạm thời:** chưa đủ số đo để kết luận 8B có khả thi trên T4 hay không. Rào cản môi trường đầu tiên (bitsandbytes với CUDA 13) đã vượt qua. Kết luận sẽ chốt sau E2/E3 (mục 5).

---

## 1. Môi trường đo thật (E1) [Đo]

Nguồn: kết quả ô E1 của notebook `poc/notebooks/poc_gpu_llada.ipynb`, chạy trên Kaggle lúc 2026-12-09T14:45:47Z. File `poc/evidence/e1_env.json` sẽ được thêm khi có gói kết quả đầy đủ.

| Mục | Giá trị |
|---|---|
| GPU | 2× Tesla T4, 15,64 GB mỗi GPU (`nvidia-smi`: 15360 MiB), compute capability 7.5, driver 580.178.04 |
| bf16 gốc | **Không** (capability < 8.0). `torch.cuda.is_bf16_supported()` vẫn trả về True do tính cả giả lập, nên không dùng được hàm này để kiểm |
| Python / OS | 3.13.16; Linux 6.18, glibc 2.39 |
| torch | 2.11.0 + CUDA 13.0 (bản sẵn của Kaggle, không cài lại) |
| Thư viện sau khi ghim theo `env.yml` d1 | transformers 4.49.0, peft 0.15.1, accelerate 1.4.0, datasets 4.8.5 (sẵn của Kaggle), numpy 2.1.3; bitsandbytes xem mục 2 |
| d1 | clone đúng commit `faf85d6dcea40477c722c467023c73b08a46cb82` |
| Model | `GSAI-ML/LLaDA-8B-Instruct`, revision `08b83a6feb34df1a6011b80c3c00c7563e963b07` |
| Tải trọng số | 16 file (6 safetensors, ≈ 16 GB) trong **1 phút 10 giây** (34–52 MB/s mỗi file) |
| Quota GPU | **30 giờ/tuần** (trang quota tài khoản, 09/12/2026). Đã dùng 2 giờ 13 phút trước lượt chạy đầy đủ (10/12/2026) |

So với môi trường d1 (Python 3.10, torch 2.6.0): Kaggle lệch cả Python lẫn torch/CUDA. Đây là rủi ro tái lập cần ghi trong báo cáo cuối.

---

## 2. Sự cố môi trường và cách xử lý [Đo]

| # | Hiện tượng | Nguyên nhân | Xử lý (đã đưa vào notebook) |
|---|---|---|---|
| 1 | E2a lỗi khi load model: `libbitsandbytes_cpu.so: undefined symbol: cquantize_blockwise_fp16_nf4` (sau 92,6 giây) | bitsandbytes 0.45.3 (bản d1 ghim) **không có bản dựng cho CUDA 13.0** (`libbitsandbytes_cuda130.so` không tồn tại), nên tự chuyển sang thư viện CPU. Import vẫn thành công, chỉ lộ lỗi khi lượng tử hóa | Ô cài đặt kiểm tra bằng **một phép lượng tử hóa 4-bit NF4 thật trên GPU**, không chỉ import. Kiểm tra hỏng thì tự nâng bitsandbytes |
| 2 | Sau khi nâng: transformers không import được (`huggingface-hub>=0.26.0,<1.0 is required ... found 2.6.0`) | Lệnh dự phòng ban đầu nâng cả `datasets`, kéo theo huggingface-hub 2.6.0 | Chỉ nâng riêng bitsandbytes với `--no-deps`. Môi trường đã hỏng thì phải mở phiên Kaggle mới (restart kernel không gỡ được gói đã cài) |
| 3 | Sau sửa: kiểm tra ra `torch 2.11.0+cu130 cuda 13.0 bnb 0.50.2` – `bnb 4-bit quantization on GPU: OK` | — | **Dùng bitsandbytes 0.50.2**, khác bản 0.45.3 của d1 |
| 4 | Pip báo xung đột với gradio, diffusers, litellm, bigframes, cudf | Gói cài sẵn của Kaggle | Không ảnh hưởng: notebook không dùng các gói này |
| 5 | Log in `Could not find cuda drivers on your machine, GPU will not be used` | Thông báo của TensorFlow khi import | Không ảnh hưởng: torch nhận đủ 2 GPU (E1) |

Quan sát về cách dùng Kaggle (10/12/2026):
- Phiên tương tác hiện hộp "Are you still there?" sau **40 phút** không thao tác. Phải có người bấm giữ phiên trong các lượt chạy dài.
- Một lượt chạy nền (Save Version, GPU T4 x2) ở trạng thái **Queued** khoảng 1 giờ mà chưa bắt đầu, nên đã hủy và chuyển sang chạy trong phiên tương tác. Chưa rõ nguyên nhân (thiếu GPU hay do phiên tương tác còn mở lúc lưu version).

---

## 3. E2 – Load 8B 4-bit và gắn LoRA

**TODO – chờ `poc/evidence/e2_load.json`.** Các số cần điền và giá trị kỳ vọng từ 03 (chỉ để đối chiếu, không phải kết quả):

| Số đo | Kết quả | Kỳ vọng [Ước tính, 03 mục 5.2] |
|---|---|---|
| Thời gian load lên GPU | TODO | — |
| VRAM sau load (`max_allocated_gb`) | TODO | ~4,8–5,6 GB |
| Số lớp `Linear4bit` / lớp không bị lượng tử hóa | TODO | `ff_out` (lớp đầu ra) có thể không bị lượng tử hóa |
| `forward` có `position_ids` không | TODO | Không (03 mục 3) |
| Logits probe hữu hạn (fp16) | TODO | — |
| Tham số LoRA thật (r = 32, `LoraConfig` d1) | TODO | ≈ 1,31 triệu × 32 ≈ 41,9 triệu |
| Module được gắn LoRA / không tìm thấy | TODO | Gắn: q, k, v, up; không có: `o_proj`, `down_proj`, `gate_proj` |
| VRAM sau gắn LoRA | TODO | — |

---

## 4. E3 – Sinh lời giải GSM8K

Thiết lập:
- 20 câu **dev** lấy ngẫu nhiên (seed 42) từ **train** của `openai/gsm8k`; không dùng test.
- Prompt và hàm sinh giống bước đánh giá của d1: 0-shot + `<reasoning>`, low-confidence remasking, temperature 0, batch 1.
- Accuracy trên 20 câu có sai số khoảng ±20 điểm (Wilson 95%), **chỉ dùng để đo thời gian và lỗi định dạng**, không dùng so sánh phương pháp.

**TODO – chờ `poc/evidence/e3_generation_summary.json`.**

| Cấu hình (gen / steps / block) | Số câu xong | giây/câu (TB / trung vị / max) | Ước tính giờ GPU cho 1.319 câu test | Tỉ lệ bị cắt | Lỗi định dạng | Logits hữu hạn | Đúng (Wilson 95%) | VRAM đỉnh |
|---|---|---|---|---|---|---|---|---|
| 128 / 64 / 32 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| 256 / 128 / 32 (cấu hình d1) | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |

Ghi chú về cách chấm: cột "Đúng" dùng parser của d1, giữ nguyên để so sánh công bằng. Parser này chấm sai vài dạng (`\boxed{1,000}` → 1.0, `\boxed{\frac{1}{2}}` → 1.0). Toàn bộ lời giải được lưu để chấm lại nếu GĐ2 đổi parser.

---

## 5. Bảng khả thi (sơ bộ)

| Hạng mục | Khả thi? | Căn cứ |
|---|---|---|
| Chạy LLaDA-8B trên GPU miễn phí (Kaggle T4) | **Chưa kết luận** | E2/E3 đang chạy |
| Lượng tử hóa 4-bit NF4 trên Kaggle | **Có, với bitsandbytes 0.50.2** | Mục 2 #3 (phép thử trên tensor nhỏ; load toàn model chờ E2) |
| Dùng nguyên môi trường `env.yml` của d1 | **Không** | Mục 2 #1 |
| bf16 như d1 | **Không** trên T4 → phải dùng fp16, sửa `diffu_grpo_train.py` dòng 82, 89 | Mục 1; 03 mục 2.2 |
| Full fine-tune 8B | **Không** | 03 mục 5.2 (> 140 GB) |
| Đánh giá toàn bộ GSM8K test | Chưa kết luận | Phụ thuộc giây/câu ở E3; ước tính 14–34 giờ GPU trở lên (03 mục 6) |
| Huấn luyện diffu-GRPO / PKL (cấu hình nhỏ) | Chưa kết luận | Cần E4 |
| Dùng GPU thứ hai của Kaggle | Không, nếu không sửa code | Trainer d1 chạy 1 tiến trình |

**Quy tắc quyết định sau E2/E3** (theo kế hoạch PoC):
- 8B load được, sinh được, không NaN → làm E4 (patch d1, `max_steps=4`, lưới G/μ/độ dài sinh tăng dần) trên 8B.
- Không → chuyển ngay sang model nhỏ (E6) và làm E4 trên model đó.

---

## 6. Ngân sách GPU

| Mục | Giá trị |
|---|---|
| Quota 1 tài khoản | 30 giờ/tuần [Đo] |
| Đã dùng cho PoC tới trước lượt chạy đầy đủ | 2 giờ 13 phút (gồm các lượt lỗi ở mục 2) |
| Lượt E1–E3 đầy đủ | TODO (mỗi cấu hình sinh bị chặn tối đa 1 giờ) |
| Số tài khoản GPU của nhóm | TODO – chờ nhóm trả lời |

TODO: khi có giây/câu (E3) và giây/bước (E4), tính số prompt huấn luyện và số câu đánh giá được trong ngân sách của nhóm.

---

## 7. Cách tái lập

1. Notebook: `poc/notebooks/poc_gpu_llada.ipynb`, commit `1cf7b9c`. Code ô cài đặt, E1–E3, E2b giữ nguyên; chỉ sửa ô `CONFIG`.
2. Kaggle: Accelerator **GPU T4 x2**, Internet **On**; tài khoản đã xác minh số điện thoại. Không cần token Hugging Face.
3. Điền `team_repo_commit` và `kaggle_gpu_quota` trong `CONFIG` trước khi Run All. Chạy thử nhanh bằng `smoke_only = True`.
4. Run All. Kết quả ở `/kaggle/working/poc/`, nén thành `/kaggle/working/poc_results.zip`.
5. Bản tóm tắt (`evidence/*.json`) commit vào `poc/evidence/`. Bản đầy đủ (log, lời giải) đưa lên Drive `large_outputs/poc/`.

Các thành phần cố định: seed 42; model revision `08b83a6`; d1 commit `faf85d6`; danh sách 20 câu dev được lưu trong kết quả.

---

## 8. Chưa xác minh

| Mục | Lý do chưa có |
|---|---|
| E2, E3 | Đang chạy trên Kaggle |
| E4, E5 | Cần E2/E3 trước; chưa viết patch d1 |
| E6 | Chỉ chạy nếu 8B không khả thi |
| E0 | Chưa chạy (việc CPU, làm sau E1–E3) |
| bitsandbytes 0.50.2 với toàn bộ model | Mới thử trên tensor 64 × 64; E2 sẽ xác nhận |
| Giới hạn thời lượng phiên Kaggle (12 giờ) | Chưa kiểm trong tài liệu Kaggle |
