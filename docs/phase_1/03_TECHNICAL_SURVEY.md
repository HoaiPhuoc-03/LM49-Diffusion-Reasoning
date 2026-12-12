# 03 – Technical Survey (GĐ1)

Người viết: Thi. Số đo E0–E4 và hướng dẫn tái lập nằm ở [05_FEASIBILITY_REPORT.md](05_FEASIBILITY_REPORT.md). Các quyết định cuối GĐ1 nằm trong [Master Design](06_MASTER_DESIGN.md).

Mục đích: tổng hợp những gì cần biết về bài báo PADRE, code d1, model LLaDA, phần cứng và dữ liệu để nhóm chốt phương án trong Master Design.

**Quy ước nguồn**
- **[Đã kiểm]**: đọc trực tiếp từ bài báo, code (kèm số dòng) hoặc model card.
- **[Đo]**: số đo thật trên Kaggle, chi tiết trong 05.
- **[Ước tính]**: tự tính, chưa đo.
- **[Chưa rõ]**: chưa xác minh được.

---

## 1. Bài báo PADRE (EACL 2026) [Đã kiểm, đọc toàn văn]

| Mục | Nội dung | Vị trí |
|---|---|---|
| Model | LLaDA-8B; "code and hyperparameter provided in" d1 | §5, chú thích 2 |
| Phần cứng | 8× A100-80G | §9.1 |
| Siêu tham số nêu rõ | AdamW, cosine LR, β = (0.9, 0.99), lr 5e-6, che prompt p = 0.15, 10k bước, early stopping theo validation | §9.1 |
| Không nêu | G (số lời giải/nhóm), độ dài sinh, số bước khử nhiễu, cấu hình LoRA, β của KL, cách tạo validation cho GSM8K, PKL khởi tạo từ Instruct hay từ model đã SFT | — |
| Reward | Reward tổng hợp format + correctness của d1 | §5 |
| PKL | Che riêng vị trí i, xấp xỉ π(yⁱ \| y⁻ⁱ) bằng đầu ra bộ khử nhiễu (eq. 16) | §4.3 |
| Mẹo gộp 1 lượt | Nối x ⊕ y ⊕ L ô mask, gán pos(L+i) = pos(i), dùng attention mask riêng. **Chỉ chính xác với 1 lớp transformer**, nên bài báo đưa ra PKL-U, PKL-T | §4.4 |
| PKL-U | Mean-field trên tập con U của câu trả lời. Che toàn bộ câu trả lời thu được xấp xỉ mean-field một bước dùng trong d1. Một tập U gồm một vị trí cho một hạng tử PKL. Quét mọi vị trí bằng các tập một phần tử rồi cộng các hạng tử sẽ khôi phục mục tiêu PKL đầy đủ. | [PADRE §9.2](https://aclanthology.org/2026.eacl-long.257.pdf#page=15) |
| Chi phí | Tính PKL riêng cho từng vị trí tốn thêm lượt tính so với d1. Bài báo lấy mẫu vị trí và tích lũy gradient. Tác giả báo cáo thời gian mỗi bước của PKL-U và PKL-T tương đương d1 trong thiết lập của họ. | [PADRE §10](https://aclanthology.org/2026.eacl-long.257.pdf#page=16) |
| Hình 4 | Văn bản chỉ nói: "At very low flops, when PKL is still picking random indices, d1 outperforms". Không có số FLOP cụ thể trong văn bản | §10 |
| Bảng 1 (GSM8K / MATH500 / MATH) | LLaDA 78.3 / 36.2 / 38.9; +SFT 81.1 / 34.8; +diffu-GRPO 81.9 / 39.2; +d1-LLaDA 82.1 / 40.2; **PKL 85.6 / 40.9 / 41.6**; PKL+ 87.3 / 42.4 / 44.3. Bảng ghi "All baseline results are from literature": baseline không chạy lại cùng điều kiện, không có seed hay độ lệch | tr. 5522 |
| Mâu thuẫn nhỏ | Lời văn: "PKL outperforms all baselines across benchmarks"; nhưng trên MATH, PKL 41.6 < Dream 7B 42.9 và VRPO 42.6; chỉ PKL+ (44.3) cao hơn | §5 |
| Code PADRE | Không công bố riêng, chỉ dẫn tới d1 | chú thích 2 |

**Hệ quả:** nhóm phải tự cài PKL trên nền code d1. Nhiều siêu tham số phải tự chọn, nên không thể tái lập đúng con số trong Bảng 1. Mục tiêu hợp lý là **so sánh tương đối PKL với diffu-GRPO trong cùng thiết lập**.

---

## 2. Code d1 (`dllm-reasoning/d1`, Apache-2.0, commit `faf85d6`) [Đã kiểm]

### 2.1. Cấu trúc và cấu hình

| Mục | Nội dung |
|---|---|
| File chính | `diffu-grpo/diffu_grpo_train.py`, `diffu_grpo_trainer.py`, `diffu_grpo_config.py`, `reward_func.py`, `data_utils.py`, `slurm_scripts/train.yaml`; `eval/generate.py`, `eval/gsm8k.py`, `eval/parsers.py`, `eval/parse_and_get_acc.py` |
| Chỗ PADRE thay đổi | `_get_per_token_logps` (`diffu_grpo_trainer.py`): d1 che toàn bộ câu trả lời + che prompt với xác suất `p_mask_prompt`, 1 lượt forward. PKL thay cách tính log-prob ở đây |
| `train.yaml` | G = 6; sinh 256 token; prompt ≤ 200; 128 bước khử nhiễu; block 32; lr 3e-6; β 0.04; ε 0.5; μ = 12; batch 6; grad accum 2; `p_mask_prompt` 0.15; seed 42 |
| Model mặc định | `model_path: LLaDA-sft-s1k-merged` (`train.yaml` dòng 6), tức model đã SFT. Muốn chạy "diffu-GRPO không SFT" phải ghi đè thành `GSAI-ML/LLaDA-8B-Instruct` |
| LoRA | r 128, α 64; `target_modules = [q_proj, k_proj, v_proj, o_proj, up_proj, down_proj, gate_proj]` (`diffu_grpo_train.py` dòng 101) |
| Lượng tử hóa | 4-bit NF4, ghi cứng trong `diffu_grpo_train.py` |
| Môi trường (`env.yml`) | Python 3.10; torch 2.6.0; transformers 4.49.0; accelerate 1.4.0; bitsandbytes 0.45.3; peft 0.15.1; datasets 3.3.2; trl commit `0f88c17` |
| Reward GSM8K | 4 thành phần định dạng (tổng ≤ 2.0) + correctness 2.0 |
| Advantage | `rewards - mean` theo nhóm (`diffu_grpo_trainer.py` dòng 546), không chia độ lệch chuẩn |
| Đánh giá | `eval/generate.py` (low-confidence remasking); `eval/gsm8k.py` (prompt 0-shot + `<reasoning>`); parser tự viết |

### 2.2. Những điểm phải xử lý khi chạy trên GPU miễn phí

| # | Vấn đề | Vị trí | Hệ quả / cách xử lý |
|---|---|---|---|
| 1 | **bf16 ghi cứng** | `diffu_grpo_train.py` dòng 82 (`bnb_4bit_compute_dtype`), 89 (`torch_dtype`) | T4 không có bf16 gốc [Đo, E1], nên phải sửa code để dùng fp16. fp16 có nguy cơ NaN và bị GradScaler bỏ qua bước |
| 2 | **LoRA lệch tên module** | dòng 101 so với `modeling_llada.py` dòng 557, 562, 856–871 | LLaDA không có `o_proj`, `down_proj`, `gate_proj` (tên tương ứng là `attn_out`, `ff_out`, `ff_proj`). PEFT chỉ báo lỗi khi không khớp tên nào, nên **LoRA chỉ gắn vào q, k, v, up**. E2 kiểm chứng bằng `print_trainable_parameters()` |
| 3 | **Bộ nhớ pha log-prob** | `_get_per_token_logps` nối μ × G chuỗi (dòng 326–341, gọi ở 464–481) | Mặc định 72 chuỗi → logits ≈ 72 × 456 × 126.464 × 2 byte ≈ 8,3 GB [Ước tính], **rất có thể OOM** trên 16 GB. Phải giảm μ, G hoặc chia nhỏ lượt forward |
| 4 | **Bẫy μ = 1** | biến `prompt_completion_ids_expanded` tạo ở dòng 464, dùng ở 481 | μ = 1 và β ≠ 0 → `NameError`. Luôn đặt μ ≥ 2 |
| 5 | **Batch phải bằng G** | comment dòng 418–420 | Code đúng khi `num_generations == per_device_train_batch_size`; nhỏ hơn có thể đọc nhầm vào padding |
| 6 | Import thừa | `wandb` (dòng 2); `reward_func.py` có `import resource` (chỉ Unix) | Phải cài `wandb`; không chạy trực tiếp trên Windows |
| 7 | Không cần flash-attn | `train.yaml` dòng 8 có `attn_implementation: flash_attention_2` nhưng code không dùng | T4 không cần flash-attn |
| 8 | Phiên bản thư viện | `env.yml` | Kaggle hiện tại (Python 3.13, torch 2.11 + CUDA 13.0) lệch xa; bitsandbytes 0.45.3 không chạy được trên GPU, phải dùng 0.50.2 [Đo, xem 05 mục 2] |
| 9 | `eval/generate.py` gọi `dist.get_rank()` | `eval/generate.py` | Chạy 1 tiến trình phải thay `dist` bằng stub (notebook PoC đã làm) |
| 10 | **Seed dạng tensor** | `forward_process` dòng 243: `set_seed(seed)` với `seed` là tensor 0 chiều (`mask_seeds` tạo ở dòng 456) | `accelerate.set_seed` gọi `random.seed(seed)`; Python ≥ 3.11 chỉ nhận None, int, float, str, bytes nên báo `TypeError` (đã thử trên Python 3.11). d1 viết cho Python 3.10, còn Kaggle dùng 3.13, nên trainer sẽ hỏng ở pha log-prob đầu tiên. Sửa: `set_seed(int(seed))`, không đổi cách che vì `torch.manual_seed` vốn đã đổi tensor sang int |
| 11 | **Thưởng đúng đáp án GSM8K so khớp chuỗi** | `reward_func.py`: `correctness_reward_func` so `extract_xml_answer(r) == answer` | Phần trong `<answer>` phải đúng nguyên chuỗi số (ví dụ `72`). Nếu model viết `\boxed{72}` như ở E3 thì thưởng đúng = 0. Prompt huấn luyện của d1 không yêu cầu `\boxed{}` nên tần suất chưa rõ. E4 (2 lượt, 11 nhóm có log): thưởng đúng > 0 ở 5 nhóm, nên so khớp vẫn ăn được; `strict_format` = 0 ở cả 11 nhóm |

Các sửa #1, #3 và #10 nằm trong `poc/patches/d1_kaggle_t4.patch`: dtype lấy theo cờ `--fp16`; tùy chọn `logps_chunk_size` chia nhỏ lượt forward ở pha log-prob (mặc định giữ nguyên hành vi gốc); `int(seed)`. Patch áp sạch trên d1 `faf85d6` (`git apply --check`).

**Câu hỏi thiết kế (cho Phước/Phong):** có sửa `target_modules` cho đúng tên của LLaDA không (thêm `attn_out`, `ff_proj`, `ff_out`)? Sửa thì LoRA phủ đủ các lớp, nhưng không còn giống thiết lập d1. Vì nhóm tự chạy lại baseline, điều kiện cần chỉ là **hai phương pháp dùng chung một thiết lập**.

---

## 3. Model LLaDA-8B-Instruct (MIT) [Đã kiểm]

| Mục | Nội dung |
|---|---|
| Kích thước | `d_model` 4096, 32 lớp, 32 head (KV 32), `mlp_hidden_size` 12288, vocab 126.464, `weight_tying` false; trọng số ≈ 16 GB bf16 (6 file safetensors) |
| Tokenizer | `PreTrainedTokenizerFast`; mask id 126336; stop token 126081 (`<\|endoftext\|>`), 126348 (`<\|eot_id\|>`) |
| transformers | README ghi 4.38.2; `config.json` ghi 4.46.3; d1 dùng 4.49.0 |
| RoPE | Vị trí sinh bằng `torch.arange(seq_len)`; `LLaDAModel.forward` (dòng 1174) và `LLaDAModelLM.forward` (dòng 1408) **không nhận `position_ids`** |
| Attention | SDPA, `is_causal=False`; nhận `attention_bias` 4D |
| KV cache | Không có: mỗi bước khử nhiễu chạy lại toàn bộ chuỗi, nên sinh chậm |
| Gradient checkpointing | Chỉ có `set_activation_checkpointing` (dòng 603, 1018); không khai báo `supports_gradient_checkpointing`, nên cờ của HF Trainer có thể báo lỗi |

**Hệ quả cho cài đặt PKL (chuyển cho Phong):**
- Mẹo gộp 1 lượt (§4.4) cần gán cùng vị trí cho các ô mask, mà forward không nhận `position_ids`, nên **phải sửa RoPE trong `modeling_llada.py`**.
- Hai cách có thể dùng giao diện forward hiện tại là che riêng từng vị trí được lấy mẫu và che đồng thời một tập con U như phương án PKL-U dự phòng của LM49. E5 sẽ đo chi phí Sampled PKL. Nếu cần thử PKL-U, dùng cấu hình tương đương để đo chi phí trên T4. [Thiết kế E5](06_MASTER_DESIGN.md#5-kiểm-tra-reward-và-e5)

---

## 4. Model ứng viên và dự phòng

| Model | Tham số | License | Ghi chú | GSM8K |
|---|---|---|---|---|
| **LLaDA-8B-Instruct** | 8B | MIT | Model của bài báo và d1; lựa chọn chính | 78.3 (Bảng 1 PADRE) |
| LLaDA-MoE-7B-A1B-Instruct | 7B, 1.4B hoạt động | Apache-2.0 | Rẻ tính toán nhưng bộ nhớ như 7B; d1 + MoE + 4-bit chưa chắc chạy | [Chưa rõ] |
| Dream-v0-Instruct-7B | ~7–8B | Apache-2.0 | Code riêng, không dùng chung d1 | 81.1 (trích lại) |
| Qwen3 diffusion ([MDLM][qwen-mdlm], [BD3LM][qwen-bd3lm]) | ~0,8B theo model card | Apache-2.0 | Framework `ZHZisZZ/dllm` có diffu-GRPO. Nhóm chưa thử các checkpoint này. | [Chưa rõ] |
| SMDM 1.1B | 1.1B | [Chưa rõ] | Có checkpoint GSM8K, code cũ | [Chưa rõ] |

**Tiêu chí chọn model nhỏ khi phải dự phòng:** độ chính xác GSM8K trước huấn luyện không được gần 0.
- Advantage = reward − trung bình nhóm. Nếu cả G lời giải đều sai, advantage vẫn khác 0 nhờ điểm định dạng, nên model **chỉ học định dạng mà không có tín hiệu đúng/sai**.
- Ví dụ: G = 6, model đúng 5% → 0,95⁶ ≈ 74% số prompt không có tín hiệu đúng/sai. Model đúng 50% → chỉ ≈ 3% số nhóm toàn đúng hoặc toàn sai.

---

## 5. Phần cứng và bộ nhớ

### 5.1. GPU miễn phí

| Mục | Thông tin | Nguồn |
|---|---|---|
| Kaggle quota | 30 giờ GPU/tuần mỗi tài khoản | [Đo] trang quota tài khoản Thi, 09/12/2026 |
| Kaggle GPU | 2× Tesla T4, 15,6 GB mỗi GPU, compute capability 7.5, **không có bf16 gốc** | [Đo] E1 |
| Kaggle phần mềm | Python 3.13, torch 2.11.0 + CUDA 13.0 | [Đo] E1 |
| Phiên tương tác | Hỏi "Are you still there?" sau 40 phút không thao tác | [Đo] quan sát 10/12 |
| Thời lượng phiên tối đa | 12 giờ | [Chưa rõ] nguồn thứ cấp |
| Colab miễn phí | T4 ~15 GB | [Chưa rõ] |
| flash-attn | Không cần (mục 2.2 #7) | [Đã kiểm] |

Lưu ý: `torch.cuda.is_bf16_supported()` trả về True trên T4 vì tính cả chế độ giả lập [Đo, E1]. Phải xác định bf16 gốc bằng compute capability ≥ 8.0.

Trainer của d1 chạy 1 tiến trình trên 1 GPU, nên GPU thứ hai của Kaggle không được dùng.

### 5.2. Bộ nhớ theo cách huấn luyện LLaDA-8B [Ước tính; E2/E4 đo]

Số tham số LoRA với các module d1 thực sự gắn được (q, k, v: 4096→4096; up: 4096→12288):
- mỗi lớp: 3 × r × 8.192 + r × 16.384 = 40.960 × r;
- 32 lớp: ≈ **1,31 triệu × r**.

Mỗi tham số học được tốn khoảng 16 byte (trọng số fp32 + gradient + 2 trạng thái AdamW).

| Cách | Trọng số model | LoRA + optimizer | Tổng chưa tính activation | Vừa T4 16 GB? |
|---|---|---|---|---|
| Full fine-tune (bf16 + AdamW) | 16 GB | ~128 GB | > 140 GB | Không |
| LoRA r = 128, model bf16 | 16 GB | ~2,7 GB | ~18,7 GB | Không |
| **LoRA r = 128 + 4-bit NF4** (mặc định d1) | ~4,8–5,6 GB* | ~2,7 GB | **~7,5–8,3 GB** | Có thể |
| **LoRA r = 32 + 4-bit NF4** | ~4,8–5,6 GB* | ~0,7 GB | **~5,5–6,3 GB** | Có |

\* Embedding và lớp đầu ra (2 × 126.464 × 4096 ≈ 1 tỉ tham số), nếu giữ 16-bit, tốn ~2,1 GB. Lớp đầu ra của LLaDA tên `ff_out` chứ không phải `lm_head`, nên chưa rõ bitsandbytes có lượng tử hóa nó không. E2 đo điều này (`linear_not_quantized`).

Kết luận: chỉ LoRA + 4-bit là khả thi. Phần còn lại của 16 GB dành cho activation và logits (mỗi chuỗi 456 token: logits ≈ 115 MB ở fp16), và chính phần này quyết định G, μ tối đa.

Số đo E4 (05 §4b): đỉnh bộ nhớ nằm ở pha sinh (khi sinh cả G lời giải một lúc) và pha forward có gradient, không phải pha log-prob không gradient. Sinh từng lời giải một: đỉnh 9,59 GiB (G2 gen 128 r32) đến 12,89 GiB (G4 gen 128 r32); G6 hết bộ nhớ ở forward có gradient (13,98 GiB đã cấp phát).

---

## 6. Chi phí tính toán [Ước tính; E3/E4 thay bằng số đo]

1 lượt forward ≈ 2 × số tham số × số token; LLaDA không có KV cache. Cấu hình d1, model 8B:

| Việc | FLOP |
|---|---|
| 1 lượt forward (456 token) | 7,3 × 10¹² |
| Sinh 1 lời giải (128 bước) | 9,3 × 10¹⁴ |
| Sinh G = 6 lời giải | 5,6 × 10¹⁵ |
| Log-prob cũ + tham chiếu (2 × μ × G lượt forward) | ~1,05 × 10¹⁵ |
| Cập nhật (μ = 12, forward + backward, 6 lời giải) | ~1,6 × 10¹⁵ |
| **Tổng / prompt huấn luyện** | **~8,2 × 10¹⁵** |
| **Đánh giá toàn bộ GSM8K test (1.319 câu)** | **~1,2 × 10¹⁸** |

Ngân sách 30 giờ T4 ở **cận trên** 10–25 TFLOPS: ≈ 1–2,7 × 10¹⁸ FLOP. 4-bit bitsandbytes chậm hơn fp16 thuần, nên thực tế có thể thấp hơn.

Hệ quả, nếu số đo không khác nhiều:
1. Đánh giá 1 lần toàn bộ test có thể tốn **14–34 giờ GPU trở lên**. Cần sinh ngắn hơn, dùng tập test con cố định seed + bootstrap, hoặc model nhỏ. E3 đo giây/câu thật để tính lại.
2. Huấn luyện: 1 tài khoản/tuần ≈ 130–330 prompt (8B, cấu hình d1), có thể ít hơn.
3. PADRE dùng 8 GPU A100 và báo cáo lợi thế của d1 ở mức FLOP rất thấp trong thiết lập của tác giả. LM49 chưa quy đổi chi phí chạy trên T4 sang cùng cách đếm FLOP, nên vị trí của các lượt chạy LM49 trên Hình 4 còn chưa xác định. [PADRE, Hình 4](https://aclanthology.org/2026.eacl-long.257.pdf#page=16)

**Gợi ý câu hỏi nghiên cứu:** "Ưu thế của PKL so với diffu-GRPO có còn ở ngân sách tính toán nhỏ không?"

---

## 7. Baseline

| Tên (Bảng 1 PADRE) | Là gì | GSM8K / MATH500 |
|---|---|---|
| LLaDA 8B | Model gốc (Instruct) | 78.3 / 36.2 |
| + SFT | Chỉ SFT trên s1K | 81.1 / 34.8 |
| **+ diffu-GRPO** | Chỉ RL từ model gốc, **không SFT** | 81.9 / 39.2 |
| + d1-LLaDA | SFT rồi diffu-GRPO ("d1" đầy đủ) | 82.1 / 40.2 |
| PKL | RL pseudo-likelihood; không rõ có SFT trước không | 85.6 / 40.9 |

**Đề xuất:** baseline chính là **diffu-GRPO không SFT, cùng checkpoint Instruct, cùng LoRA, cùng cấu hình**. Khi đó PKL chỉ khác baseline ở cách tính log-prob. Trong báo cáo gọi là "diffu-GRPO", không gọi "d1". Thêm "LLaDA-8B-Instruct không huấn luyện" làm mốc tham chiếu (chỉ cần đánh giá).

---

## 8. Dữ liệu

| Dataset | Quy mô | Ghi chú |
|---|---|---|
| [GSM8K (`openai/gsm8k`)][gsm8k], cấu hình `main` | 7.473 train / 1.319 test | MIT. Không có dev. Notebook PoC lấy 20 câu dev từ train với seed 42 và lưu ID. |
| [MATH-500][math500] | 500 câu | Chỉ có split test. |
| [`hllj/vi_gsm8k`][vi-gsm8k] | `vi_train.json`, `vi_test.json` | MIT. Dataset card ghi bản dịch dùng GPT-3.5. Mục 8.1 ghi kết quả rà mẫu. |
| Dữ liệu giữa kỳ (CV11 Hán Nôm, batch D) | 13 bài; 13.966 chữ (444 `[MASK]`); 903 cặp câu | File text: `Text/Han`, `Text/PhienAm`, `Dataset1_OCR/<bài>/rec_gt.txt`, `Dataset2_DichNghia/.../*_dich_am_parallel.tsv` |

Có hai cách dùng dữ liệu giữa kỳ để lấy điểm cộng (thí nghiệm phụ, quy mô nhỏ):

| | A. Phiên âm Hán Việt | B. Khôi phục chữ bị che |
|---|---|---|
| Input → Output | `乾安寺碑記` → chuỗi âm tiết | `乾安寺[M]記` → `碑` |
| Nhãn | `*_dich_am_parallel.tsv` (gióng 1–1) | `Text/Han/*.txt`, che nhân tạo; không dùng `[MASK]` thật |
| Chấm điểm | % âm tiết đúng vị trí; phải chốt cách xử lý lệch độ dài | Exact match từng chữ |
| Chia tập | Theo bài, không theo câu (tránh rò rỉ) | Theo bài |
| Cần đo trước (E0) | Số token / âm tiết | % chữ Hán = 1 token |

### 8.1. Kết quả E0 [Đo, CPU]

Tokenizer LLaDA-8B-Instruct (revision `08b83a6`), prompt huấn luyện của d1 (chat template + `SYSTEM_PROMPT`). Lệnh chạy `.venv/Scripts/python.exe poc/scripts/check_tokenizer_coverage.py --config configs/poc_cpu.json` (≈ 8 giây). [Script E0](../../poc/scripts/check_tokenizer_coverage.py) · [Cấu hình](../../configs/poc_cpu.json) · [JSON kết quả E0](../../poc/evidence/e0_tokenizer_summary.json)

**Chữ Hán giữa kỳ** (nhãn `Dataset1_OCR/*/rec_gt.txt`: 13.966 token, gồm 444 `[MASK]` và 13.522 chữ Hán, 1.902 chữ khác nhau):

| Số đo | Kết quả |
|---|---|
| Chữ khác nhau mã hóa thành 1 token | 63,3% |
| Lượt xuất hiện mã hóa thành 1 token | 77,1% |
| Token / chữ (theo lượt xuất hiện; tối đa) | 1,23 (tối đa 3) |
| Token / chữ khi mã hóa cả dòng | 1,18 |
| Mã hóa rồi giải mã không ra đúng chữ | 0% |
| Chữ bị tách nhiều nhất (đều 2 token) | 號 (116 lần), 輝 (90), 處 (51), 國 (42), 參 (40), 陳 (39), 壽 (37) … chủ yếu chữ phồn thể |
| Chuỗi `[MASK]` | 3 token thường (`[M`, `ASK`, `]`), **không** phải token đặc biệt. Token che của LLaDA là `<\|mdm_mask\|>` (id 126336) |

Hệ quả cho nhiệm vụ B: chữ Hán không bị tách vụn (đa số 1 token, còn lại 2–3 token, giải mã đúng 100%). Nhưng gần 1/4 lượt chữ cần hơn 1 token, nên "che 1 chữ" phải che **tất cả token của chữ đó**, và chấm điểm theo chữ chứ không theo token. Không đưa chuỗi `[MASK]` vào prompt; nếu dùng cơ chế che của LLaDA thì dùng `<|mdm_mask|>`.

**Phiên âm** (903 cặp, 13.661 âm tiết): 2,84 token / âm tiết. Một cặp (chữ Hán + phiên âm) dài trung vị 37 token, p95 159, tối đa 1.016.

**Độ dài prompt GSM8K** (so với `max_prompt_length = 200`; trainer d1 cắt từ bên trái, tức mất phần đầu gồm `SYSTEM_PROMPT`):

| Tập | Trung vị | p95 | Tối đa | Vượt 200 |
|---|---|---|---|---|
| GSM8K train | 99 | 144 | 263 | 11 / 7.473 (0,15%) |
| GSM8K test | 101 | 148 | 232 | 2 / 1.319 (0,15%) |
| `vi_gsm8k` train | 186 | 319 | 843 | **3.037 / 7.473 (40,6%)** |
| `vi_gsm8k` test | 191 | 331 | 8.633 | **583 / 1.319 (44,2%)** |

**`hllj/vi_gsm8k`** (7.473 train / 1.319 test, trường `index`, `question`, `explanation`, `answer`):
- `index` khớp thứ tự GSM8K gốc; `answer` trùng đáp án tiếng Anh 100% (nhiều khả năng chép lại, không phải dịch).
- `explanation` là lời giải đã rút gọn, không còn các phép tính `<<…>>` như bản gốc.
- Tập hợp các số trong đề tiếng Việt trùng bản tiếng Anh ở 89,1% câu. 10,9% câu lệch chỉ là chỉ báo thô của lỗi dịch số liệu: phép so khớp đếm nhầm cả trường hợp dịch đúng mà đổi chữ thành số (ví dụ "one inch" → "1 inch", câu 204), và bỏ sót lỗi dịch số viết bằng chữ (câu 839 bên dưới).
- Câu hỏi tiếng Việt dài gấp 2,56 lần số token (trung vị). Có 44 câu train và 8 câu test dài hơn 5 lần bản gốc. Ví dụ câu test 503 bị lặp một câu vô hạn, dài 15.810 ký tự.
- Đọc 10 cặp mẫu ngẫu nhiên từ tập train (seed 42; file bằng chứng, mục `vi_gsm8k.samples_for_reading`). Cả 10 đáp án đều trùng bản gốc. Chất lượng dịch câu hỏi:
  - 5/10 câu dịch đúng nghĩa, tự nhiên (câu 912, 1143, 2006, 6033, 6074).
  - 4/10 câu có lỗi nhỏ, không đổi đáp án: dịch sai thuật ngữ ("hedge fund" → "quỹ đầu tư đa dạng", lời giải viết sai chính tả "quỹ chung khoán", câu 1828); lời giải đổi đơn vị "pound" thành "quả" (câu 2253); dùng dấu phẩy thập phân kiểu Việt `$0,50` (câu 5238); câu hỏi thừa ký tự xuống dòng ở cuối (câu 204).
  - 1/10 câu dịch sai nghĩa làm đề không còn khớp đáp án (câu 839): "one and a half omelets" thành "một nửa trứng trứng", "omelet" thành "trứng trứng". Lời giải của câu này cũng tính sai: ghi "292 + 25 = 317", trong khi 26,5 + 35 + 150 + 55,5 = 267 và 267 + 25 = 292.
  - Mẫu 10 câu quá nhỏ để ước lượng tỉ lệ lỗi dịch; cần đọc thêm hoặc so khớp tự động theo nghĩa nếu dùng tập này.

Hệ quả: nếu dùng `vi_gsm8k` phải (1) tăng `max_prompt_length` lên khoảng 320 (phủ p95), làm tăng bộ nhớ và thời gian; (2) lọc các câu dài bất thường; (3) không dùng `explanation` làm lời giải mẫu; (4) chấm điểm bằng đáp án tiếng Anh gốc và chuẩn hóa dấu phẩy thập phân khi trích số.

---

## 9. Rủi ro kỹ thuật

| Rủi ro | Dấu hiệu | Xử lý |
|---|---|---|
| fp16 trên T4 gây NaN | logits NaN ở E3/E4 | Tính phần nhạy bằng fp32, hoặc 8-bit; không được thì dùng model dự phòng |
| GradScaler bỏ qua bước | scale giảm, LoRA không đổi | Chạy ≥ 4 bước; giảm `init_scale` hoặc giữ LoRA fp32 |
| OOM ở pha log-prob (μ × G chuỗi) | OOM trước `compute_loss` | Giảm μ, rồi G; chia lượt forward |
| μ = 1 với β ≠ 0 | `NameError` | Luôn μ ≥ 2 |
| Cờ gradient checkpointing của Trainer | lỗi không hỗ trợ | Dùng `set_activation_checkpointing` |
| Môi trường Kaggle thay đổi | lỗi import / bitsandbytes / remote code | Ghim `revision` của model; ô cài đặt kiểm tra lượng tử hóa 4-bit thật trên GPU; ghi phiên bản vào kết quả |
| Đánh giá quá đắt | giây/câu lớn ở E3 | Test con cố định seed + bootstrap, sinh 128 token |
| Parser d1 chấm sai | `\boxed{1,000}` → 1.0; `\boxed{\frac{1}{2}}` → 1.0 | Giữ parser d1 để so sánh công bằng; lưu toàn bộ lời giải để chấm lại nếu đổi parser |
| `vi_gsm8k` dịch sai số liệu | đáp án lệch bản gốc | Đếm tỉ lệ lệch trên mẫu; chỉ dùng nếu thấp |

---

## 10. Chưa xác minh

| Mục | Cách xác minh | Trạng thái |
|---|---|---|
| VRAM sau khi load 8B 4-bit, lớp nào không bị lượng tử hóa | E2 | **Đã đo** (05 mục 3): 5,67 GB; `ff_out` đầu ra giữ 16-bit |
| Số tham số LoRA thật và module được gắn | E2 (`print_trainable_parameters`) | **Đã đo** (05 mục 3.2): 41.943.040 (r = 32), chỉ q, k, v, up |
| Giây/câu khi sinh, tỉ lệ bị cắt, NaN với fp16 | E3 | **Đã đo** (05 mục 4, 20 câu dev): 30,2 s (gen 128), 74,4 s (gen 256), không bị cắt, không NaN |
| Một bước cập nhật thật bằng trainer d1 trên T4 | E4 (`poc/notebooks/poc_gpu_e4.ipynb` + patch d1) | Đã có cập nhật LoRA ở G = 2, gen 128 hoặc 256, rank 32, và ở G = 4, gen 128, rank 32 khi sinh từng lời giải. Rank 128 cũng cập nhật được ở G = 2, gen 128. Cấu hình G = 6, μ = 2, gen 128, rank 32 hết bộ nhớ ở forward có gradient. |
| Cập nhật LoRA và chi phí của Sampled PKL trên LLaDA-8B | E5 | Chờ kiểm chứng trong GĐ2. PKL-U là phương án dự phòng theo Master Design. |
| Model nhỏ dự phòng | E6 | Chưa làm |
| Độ phủ tokenizer với chữ Hán, độ dài prompt | E0 | **Đã đo** (mục 8.1): 77,1% lượt chữ Hán là 1 token; 0,15% prompt GSM8K và 40,6% prompt `vi_gsm8k` vượt 200 token |
| Kaggle phiên tối đa 12 giờ | Tài liệu Kaggle | Chưa kiểm |

---

## 11. Câu hỏi trước khi chốt Master Design

[Master Design](06_MASTER_DESIGN.md) ghi các quyết định cuối GĐ1. Ngân sách GPU thực tế của nhóm vẫn chưa chốt.

1. Câu hỏi nghiên cứu: "PKL vs diffu-GRPO ở ngân sách nhỏ"?
2. Baseline chính: diffu-GRPO không SFT (mục 7)?
3. Có sửa `target_modules` của LoRA cho đúng tên LLaDA không (mục 2.2)?
4. Mỗi thành viên có GPU Kaggle không, quota bao nhiêu? (Quyết định số prompt huấn luyện được.)
5. Dữ liệu điểm cộng: `vi_gsm8k`, dữ liệu giữa kỳ (A hay B), hay cả hai?

---

## 12. Nguồn

- [Bài báo PADRE](https://aclanthology.org/2026.eacl-long.257.pdf)
- [Repo d1 tại commit `faf85d6`](https://github.com/dllm-reasoning/d1/tree/faf85d6dcea40477c722c467023c73b08a46cb82). Các phần đã đọc gồm trainer, cấu hình, reward, `env.yml` và mã đánh giá. [Trainer tại commit đã đọc](https://github.com/dllm-reasoning/d1/blob/faf85d6dcea40477c722c467023c73b08a46cb82/diffu-grpo/diffu_grpo_trainer.py) · [Patch chạy trên T4](../../poc/patches/d1_kaggle_t4.patch)
- [Repo LLaDA](https://github.com/ML-GSAI/LLaDA) · [LLaDA-8B-Instruct tại revision `08b83a6`](https://huggingface.co/GSAI-ML/LLaDA-8B-Instruct/tree/08b83a6feb34df1a6011b80c3c00c7563e963b07)
- [LLaDA-MoE-7B-A1B-Instruct](https://huggingface.co/inclusionAI/LLaDA-MoE-7B-A1B-Instruct) · [Dream-v0-Instruct-7B](https://huggingface.co/Dream-org/Dream-v0-Instruct-7B)
- [Framework dLLM](https://github.com/ZHZisZZ/dllm) · [Qwen3 MDLM][qwen-mdlm] · [Qwen3 BD3LM][qwen-bd3lm] · [Repo SMDM và hướng dẫn GSM8K](https://github.com/ML-GSAI/SMDM#math-reasoning)
- [GSM8K][gsm8k] · [MATH-500][math500] · [Dataset card `vi_gsm8k` tại revision E0](https://huggingface.co/datasets/hllj/vi_gsm8k/raw/ea73073230d47321ee7f3b7e54934b827e13237a/README.md)
- [Báo cáo khả thi](05_FEASIBILITY_REPORT.md) · [Notebook E1–E3](../../poc/notebooks/poc_gpu_llada.ipynb) · [Notebook E4](../../poc/notebooks/poc_gpu_e4.ipynb)

[gsm8k]: https://huggingface.co/datasets/openai/gsm8k
[math500]: https://huggingface.co/datasets/HuggingFaceH4/MATH-500
[vi-gsm8k]: https://huggingface.co/datasets/hllj/vi_gsm8k
[qwen-mdlm]: https://huggingface.co/dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1
[qwen-bd3lm]: https://huggingface.co/dllm-hub/Qwen3-0.6B-diffusion-bd3lm-v0.1
