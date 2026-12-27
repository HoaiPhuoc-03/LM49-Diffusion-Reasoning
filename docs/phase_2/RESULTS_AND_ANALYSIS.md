# LM49 Giai đoạn 2 — Kết quả Thực nghiệm và Phân tích

**Chủ trì:** Phước (Tích hợp & Phân tích Nghiên cứu) · **Mã nguồn:** `main @ 4b75974` · **Script tái lập:** [`scripts/analyze_task_c.py`](../../scripts/analyze_task_c.py)  
**Phạm vi:** Đối chứng hậu huấn luyện RL giữa **Sampled-Position Pseudo-Likelihood (`Sampled PKL`)**, **Adapted Diffu-GRPO (`mean_field`)** và **`Base`** chưa huấn luyện trên `GSAI-ML/LLaDA-8B-Instruct` với tập GSM8K tiếng Anh (`test_200_seed42.jsonl`, $N = 200$).

---

## 1. Xác nhận Nguồn gốc (Provenance) và Tính Tái lập

Cả 3 mô hình được đánh giá trên cùng 200 câu test cố định, cùng cấu hình sinh (`gen_length=256`, `steps=128`, `block_length=32`, `temperature=0.0`, `remasking=low_confidence`, `seed=42`) và cùng bộ chấm số học chặt (`src/lm49/evaluation/math_answers.py`).

| Thành phần | Hiện vật chính thức đã khóa | SHA-256 / Kết quả kiểm định |
|---|---|---|
| Mô hình nền | `GSAI-ML/LLaDA-8B-Instruct` (NF4 4-bit, FP16, LoRA `r=32, α=64`) | Revision `08b83a6feb34df1a6011b80c3c00c7563e963b07` |
| Dữ liệu Train / Eval | `train.jsonl` (480 prompt, `seed=42`) · `test_200_seed42.jsonl` (200) | Raw test: `0420bfb8...45cff` · Canonical: `66a4ab55...dcdc` |
| `Adapted Diffu-GRPO` | Thi (`20261221_train_mean_field_n480_s42/adapter/`) | `4a96e39cb2741df7962e92f02c639d20f9f2eac851dbbb3e00f5283f03791cdf` |
| `Sampled PKL` (`K=8, mb=2`) | Phong (`final_adapter_20261221_train_sampled_pkl_k8_n480_s42/`) | `ee2c2585ed8a1a050367d27dfef32f30b4916cfe0c1bd426653afb22a08bae93` |
| Kết quả đánh giá | Drive `large_outputs/task_c_results/` (`base/adapted/sampled.jsonl`) | Khớp 5/5 `code_sha256` của `main`; chấm lại CPU **`0/600` sai lệch**; `0` mask thừa; `0/200` chạm trần độ dài |

> **Ghi chú về lượt `mean_field` chạy phụ:** Trong phiên train GPU, Phong cũng chạy song song một lượt `mean_field` riêng (`76c5878c...`, `124` nhóm có tín hiệu, `245/248` bước cập nhật, `9,76 h`; ghi trong [`METHOD_CHECKS.md`](./METHOD_CHECKS.md)). Vì đánh giá test chính thức dùng checkpoint của Thi trên Drive (`4a96e39c...`), **toàn bộ bảng huấn luyện, chi phí và độ chính xác dưới đây khóa thống nhất theo cặp `(Thi mean_field 4a96e39c..., Phong sampled_pkl ee2c2585...)`** khớp với [`TRAIN_COST.md`](./TRAIN_COST.md). Lượt chạy phụ của Phong chỉ được ghi nhận như bằng chứng đối chiếu về biến thiên giữa các lượt chạy (`120` vs. `124` nhóm tín hiệu; `2` vs. `3` bước bỏ qua do GradScaler).

---

## 2. Kết quả Định lượng trên `test_200_seed42.jsonl` (RQ1 & RQ2)

### 2.1. Hiệu năng tổng thể ($N = 200$)

| Mô hình | Đúng / 200 | Accuracy (%) | Wilson 95% CI (%) | Parse Rate (%) | Acc \| Parse OK (%) | Trạng thái (`ok` / `inv` / `miss`) | Độ dài TB (tok) |
|---|---:|---:|---|---:|---:|---|---:|
| **`Base`** | 147 / 200 | **73,50** | `[66,98; 79,13]` | 88,50 (177) | **83,05** (147/177) | `177 / 19 / 4` | 232,7 |
| **`Adapted Diffu-GRPO`** (`mean_field`) | 142 / 200 | **71,00** | `[64,36; 76,85]` | **90,50** (181) | 78,45 (142/181) | `181 / 14 / 5` | 227,7 |
| **`Sampled PKL`** (`K=8, mb=2`) | 147 / 200 | **73,50** | `[66,98; 79,13]` | 90,00 (180) | 81,67 (147/180) | `180 / 17 / 3` | 230,9 |

*Nguồn trích xuất đáp án (`answer_tag` / `boxed` / `answer_tag_unclosed` / `label` / `none`):* `Base` `126 / 41 / 29 / 0 / 4`; `Adapted Diffu-GRPO` `138 / 27 / 29 / 1 / 5`; `Sampled PKL` `119 / 46 / 31 / 1 / 3`.

### 2.2. So sánh ghép cặp, Kiểm định Thống kê và Phân rã Chuyển trạng thái

| Cặp so sánh | Cùng đúng | Cùng sai | Sửa đúng (`0→1`) | Bị hỏng (`1→0`) | $\Delta$ (pp) | McNemar $p$ | Paired Bootstrap 95% CI (pp) | Số câu đổi raw text |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| **`Sampled PKL` vs. `Base`** (RQ1) | 134 | 40 | 13 *(9 parse, 4 số)* | 13 *(7 parse, 6 số)* | **0,00** | `1,0000` | `[-5,00; +5,00]` | **103 / 200 (51,5%)** |
| **`Adapted Diffu-GRPO` vs. `Base`** | 122 | 33 | 20 *(15 parse, 5 số)* | 25 *(14 parse, 11 số)* | **-2,50** | `0,5515` | `[-9,50; +4,00]` | **164 / 200 (82,0%)** |
| **`Sampled PKL` vs. `Adapted Diffu-GRPO`** (RQ2) | 125 | 36 | 22 *(13 parse, 9 số)* | 17 *(11 parse, 6 số)* | **+2,50** | `0,5224` | `[-3,50; +8,50]` | **174 / 200 (87,0%)** |

*Ghi chú:* `(X parse, Y số)` tách số ca chuyển trạng thái theo việc phía sai là lỗi parse (`invalid`/`missing`) hay sai giá trị số đã parse (`ok`). Bootstrap dùng $B = 10{,}000$, `seed = 42`.

**Ba nhận xét định lượng chính:**
1. **Chưa có chênh lệch nào đạt ý nghĩa thống kê ($p > 0{,}52$).** Dưới ngân sách 480 prompt, `Sampled PKL` giữ ngang `Base` (`73,50%`, $\Delta = 0{,}00\text{ pp}$) và cao hơn `Adapted Diffu-GRPO` `+2,50 pp` (`73,50%` vs. `71,00%`, $p = 0{,}5224$).
2. **Adapter thực sự làm thay đổi mạnh quỹ đạo giải mã dù độ đổi trọng số nhỏ.** Dù $\max|\Delta W| \approx 1{,}5\text{–}1{,}6 \times 10^{-4}$, giải mã greedy 128 bước làm đổi văn bản sinh nguyên gốc ở **51,5%** câu test với `Sampled PKL` và **82,0%** với `Adapted Diffu-GRPO`.
3. **Cải thiện định dạng che lấp sự suy giảm suy luận số học.** **69,2%** (`9/13`) ca sửa đúng của `Sampled PKL` và **75,0%** (`15/20`) của `Adapted Diffu-GRPO` thực chất là sửa lỗi định dạng parser chặt chứ không phải sửa lỗi suy luận. Trên nhóm câu parse hợp lệ (`Acc | Parse OK`), `Adapted Diffu-GRPO` giảm `-4,60 pp` (`83,05% → 78,45%`, ròng `-6` câu số học: `+5 / -11`), trong khi `Sampled PKL` bảo toàn khá tốt năng lực của `Base` (`81,67%`, ròng `-2`: `+4 / -6`).

---

## 3. Chi phí Tính toán và Đánh đổi Chất lượng – Chi phí (RQ3)

Mọi lượt chạy thực hiện trên Kaggle NVIDIA Tesla T4 (14,56 GiB VRAM khả dụng/GPU). Số liệu train lấy từ [`TRAIN_COST.md`](./TRAIN_COST.md) (đã loại trùng 6 prompt quanh `step_0460`), bổ sung mốc wall-clock 2 phiên của Phong ([`METHOD_CHECKS.md`](./METHOD_CHECKS.md)) và thời gian eval 200 câu của Kiệt.

| Chỉ số chi phí & động học | `Base` | `Adapted Diffu-GRPO` (`mean_field`, Thi) | `Sampled PKL` (`K=8, mb=2`, Phong) | Tỉ số (`PKL / MF`) |
|---|---:|---:|---:|---:|
| Nhóm có tín hiệu / 480 prompt | — | 120 (25,0%) | 133 (27,7%) | 1,11× |
| Bước cập nhật thật / tổng số lần thử | — | 238 / 240 (2 scaler skips) | **266 / 266 (0 scaler skips)** | 1,12× |
| Trung vị `grad_norm_before_clip` | — | 3,10 *(232/238 = 97,5% bị clip)* | **0,217** *(46/266 = 17,3% bị clip)* | 0,07× |
| Dải ratio `μ=1` & `clip_frac` lớn nhất | — | `[0,689; 1,688]` *(max `1,98%`)* | **`[0,938; 1,061]` *(max `0,00%`)*** | — |
| Thời gian train thuần (`generate` + tối ưu) | — | **9,59 h** (`98,6%` ở `generate`) | **11,30 h** (`88,8%` ở `generate`) | **1,18×** |
| Thời gian tối ưu / nhóm có tín hiệu | — | **4,17 s** (`500,9 s / 120`) | **34,28 s** (`4.558,8 s / 133`) | **8,22×** |
| Tổng wall-clock Kaggle (mọi phiên train) | — | 9,72 h *(2 phiên)* | 11,60 h *(11,05 h + 0,55 h)* | 1,19× |
| Peak VRAM khi train (GiB) | — | 11,08 *(prompt 86, 218 tok)* | **10,85** *(prompt 86, 218 tok)* | 0,98× |
| Thời gian eval 200 câu test | 4,03 h (`72,6 s/câu`) | 4,64 h (`83,5 s/câu`) | 4,84 h (`87,2 s/câu`) | 1,04× |

**Tổng kết đánh đổi chất lượng – chi phí:** Chấm $K = 8$ bản sao che đơn token tường minh làm pha tối ưu đắt gấp **8,22×** so với mean-field một bước (`34,28 s` vs. `4,17 s`), trong khi chia chunked microbatch backward (`microbatch_size = 2`) giữ VRAM đỉnh **thấp hơn 0,23 GiB** (`10,85` vs. `11,08 GiB`). Do pha sinh rollout chiếm ưu thế (`88,8%–98,6%`), tổng thời gian train thuần chỉ tăng **+17,8%** (`11,30 h` vs. `9,59 h`). Ở quy mô 480 prompt, chi phí tăng thêm này mang lại độ ổn định tối ưu cao hơn hẳn và tránh tụt điểm so với `mean_field` (`+2,5 pp`, `0` FP16 skips), nhưng chưa đủ ngân sách bước cập nhật để đẩy accuracy vượt `Base`.

---

## 4. Phân tích Cơ chế: Liên kết Động học Train với Kết quả Test

Vì sao `Sampled PKL` bảo toàn chính sách gốc (`51,5%` đổi text, `0,0 pp`) trong khi `Adapted Diffu-GRPO` bị trượt mạnh hơn (`82,0%` đổi text, `-2,5 pp`)?

1. **Suy giảm gradient do xác suất gần tuyệt đối (*Near-Certainty Gradient Attenuation*):** Với phân phối softmax điều kiện $p_\theta(y_i \mid y_{-i}, x)$, ta có $\|\nabla_z \log p_\theta(y_i \mid y_{-i}, x)\|_2 \le \sqrt{2}(1 - p_{y_i})$. Trên toàn bộ 480 prompt của `Sampled PKL`, có tới **89,5%** (`1.904/2.128`) vị trí che đơn token đạt $p \ge 0{,}99$ (trung bình $\ell_{\mathrm{old}} = -0{,}135$) nhờ ngữ cảnh hai chiều nguyên vẹn quanh vị trí bị che. Ngược lại, khi che toàn bộ lời giải (`mean_field`, ghi nhận ở cả E5 với `old_logp_mean ∈ [-3,58; -2,56]` lẫn lượt đối chiếu 480 prompt của Phong chỉ có **3,2%** token đạt $p \ge 0{,}99$, trung bình $\ell_{\mathrm{old}} = -3{,}266$), mức bất định lớn hơn rất nhiều. Hệ quả là lượt `mean_field` của Thi có trung vị norm gradient lớn gấp ~14× (`3,10` vs. `0,217`), kích hoạt gradient clipping ở `97,5%` số bước (chủ yếu làm cân lại trọng số giữa các bước do Adam chuẩn hóa theo $\sqrt{\hat{v}}$, xem [`TRAIN_COST.md` §4.2](./TRAIN_COST.md)), phát sinh `2` bước tràn FP16 (`scale: 32768 → 8192`) và dải ratio `μ=1` rộng (`[0,689; 1,688]`), gây trượt chính sách mạnh hơn khi không có KL regularization (`kl_coef = 0,0`).
2. **Phù hợp với chế độ ngân sách thấp trong PADRE:** Bài báo PADRE (Shankar, 2026) huấn luyện 10.000 bước trên 8× A100 và chỉ ra rằng đường reward của PKL chỉ tách rõ khỏi `d1` sau khoảng `1.000` bước (Hình 3) và ngang hoặc thấp hơn `d1` ở vùng FLOP rất nhỏ (Hình 4). Lượt chạy 480 prompt của nhóm (`238–266` bước cập nhật thật, `G = 2`, tương đương ~2,5% ngân sách bước của PADRE) nằm trọn trong vùng khởi đầu đó: reward nhị phân nhanh chóng kéo chuẩn hóa định dạng (`parse_rate`: `88,5% → 90,0%–90,5%`), nhưng chưa đủ tín hiệu để cải thiện suy luận nhiều bước mà không bị nhiễu.

---

## 5. Phân tích Lỗi Định tính ($N = 200$)

Đọc trực tiếp các lời giải ghép cặp trên toàn bộ nhóm chuyển trạng thái cho thấy 5 dạng lỗi chính: **(i) định dạng / parser chặt**, **(ii) trượt tính toán số học**, **(iii) đọc nhầm ràng buộc / kiến thức nền**, **(iv) đảo ngược đơn vị / tốc độ**, và **(v) rơi chữ số / lỗi ghép token khuếch tán**.

### 5.1. Mười ví dụ ghép cặp tiêu biểu

| ID (Gold) | Base | MF | PKL | Nhóm chuyển trạng thái | Cơ chế lỗi / sửa lỗi quan sát trực tiếp |
|---|---:|---:|---:|---|---|
| **`main/test/1149`** (`93`) ★ | `84` (✗) | `inv` (✗) | **`93` (✓)** | Chỉ PKL sửa đúng | **Kiến thức lịch:** Base & MF mặc định tháng 5 có 4 tuần (`21×4=84`; MF còn hỏng format); PKL dùng đúng 31 ngày (`3×31=93`). |
| **`main/test/247`** (`32`) | `29` (✗) | **`32` (✓)** | **`32` (✓)** | Cả 2 RL sửa đúng | **Bỏ sót số hạng:** Base tính `12+43=55`, `15+4=19` rồi quên cộng `19` (`55+22=77 → 29`); cả 2 nhánh RL cộng đủ 5 khoản (`96/3=32`). |
| **`main/test/6`** (`260`) ★ | `inv` (✗) | **`260` (✓)** | **`260` (✓)** | Cả 2 RL sửa format | **Parser chặt:** Base tính đúng `260` nhưng viết hỏng thẻ `<answer> \[ \boxed{260} </answer>`; cả 2 nhánh RL xuất sạch `<answer>\boxed{260}</answer>`. |
| **`main/test/1300`** (`120`) | `inv` (✗) | `inv` (✗) | **`120` (✓)** | Chỉ PKL sửa format | **Ký tự `\$` trong `\boxed`:** Cả 3 đều tính ra `120`, nhưng Base & MF viết `\boxed{\$120}` ngoài thẻ `<answer>` (bị từ chối); PKL xuất sạch `\boxed{120}`. |
| **`main/test/451`** (`11050`) ★ | **`11050` (✓)** | `10050` (✗) | **`11050` (✓)** | MF hỏng; PKL giữ đúng | **Trượt phép nhân:** MF lập đúng biểu thức `170 × 65` nhưng ghi kết quả `10050`; Base & PKL giữ nguyên `11050`. |
| **`main/test/1285`** (`1218`) | **`1218` (✓)** | `118` (✗) | **`1218` (✓)** | MF hỏng; PKL giữ đúng | **Đọc nhầm số + rơi chữ số:** MF đọc `1,360` thành `1,300` (`1300-142=1158`) rồi rơi chữ số thành `\boxed{118}` (kèm lỗi token `"sheou"`). |
| **`main/test/505`** (`1600`) | **`1600` (✓)** | **`1600` (✓)** | `800` (✗) | Chỉ PKL bị hỏng | **Sai tối ưu ràng buộc:** Base & MF chọn mua 4 tấm `2×8` (`4×400=1600`); PKL xét lẫn lộn tổ hợp và xuất `800` (lỗi token `"80icle sticks"`). |
| **`main/test/1310`** (`64`) | **`64` (✓)** | `128` (✗) | `32` (✗) | Cả 2 RL đều hỏng | **Đảo ngược tốc độ:** MF nhầm tổng thời gian với pace (`2×16=32 min/mi → 128`); PKL đảo "nhanh gấp đôi" thành chậm một nửa (`32`). |
| **`main/test/209`** (`145`) | `1450` (✗) | `1450` (✗) | `1450` (✗) | Cả 3 cùng sai | **Đổi đơn vị (lệch 10×):** Cả 3 tính đúng `$34.800` cho 20 tá cốc nhưng đều viết `"since a dozen 24 cups"` rồi chia cho `24` thay vì `240`. |
| **`main/test/13`** (`18`) | `30` (✗) | `36` (✗) | `miss` (✗) | Cả 3 cùng sai | **Đại số nhiều bước:** Base (`30`) & MF (`36`) biến đổi sai `(2x/3)-2`; PKL dừng giữa chừng và không ghi đáp án cuối (`missing`). |

*(★ Đề xuất 3 ví dụ đưa vào thân bài Mục 6 của bài báo ACL: `main/test/1149`, `main/test/6` và `main/test/451` — minh họa đủ 3 cơ chế cốt lõi: sửa suy luận thật, sửa định dạng parser chặt, và trượt chính sách ở mean-field vs. bảo toàn ở PKL; cả 10 ví dụ đặt ở Appendix B.)*

---

## 5.2. Đánh giá Mở rộng Đa ngôn ngữ Zero-Shot (`EN → VI` trên `Vi-GSM8K-50`)

Để kiểm tra khả năng chuyển giao đa ngôn ngữ của các adapter RL huấn luyện trên tiếng Anh mà không huấn luyện lại mô hình và không chạm vào mã lõi, nhóm tinh lọc và kiểm duyệt thủ công 50 câu tiếng Việt ghép cặp 1–1 theo `source_index` từ `hllj/vi_gsm8k` (`ea730732...`) với `test_200_seed42.jsonl` ([`data/splits/vi_test_50_seed42.jsonl`](../../data/splits/vi_test_50_seed42.jsonl), SHA-256 `714d6324...`), sau đó đánh giá zero-shot cùng 3 checkpoint chính thức trên Kaggle `GPU T4 x2` ([`notebooks/phase2_eval_vi_gsm8k_kaggle.ipynb`](../../notebooks/phase2_eval_vi_gsm8k_kaggle.ipynb), `169,3 phút`, khớp 5/5 `code_sha256`, `0/150` sai lệch chấm lại CPU). Chi tiết đầy đủ trình bày tại [`VI_CROSS_LINGUAL_ANALYSIS.md`](./VI_CROSS_LINGUAL_ANALYSIS.md).

| Mô hình | `EN-50` Acc (%) | `VI-50` Acc (%) | `VI-50` Parse Rate (%) | `VI-50` Cận trên nới lỏng\* | $\Delta_{\text{VI}-\text{EN}}$ (McNemar $p$) | $\Delta_{\text{VI}}$ vs. Base (McNemar $p$) |
|---|---:|---:|---:|---:|---|---|
| **`Base`** (`LLaDA-8B-Instruct`) | 80,0 (40/50) | **16,0** (8/50) | 80,0 (40/50) | 24,0 (12/50) | **-64,0 pp** ($4{,}66 \times 10^{-10}$) | — |
| **`Adapted Diffu-GRPO`** (`mean_field`) | 70,0 (35/50) | **22,0** (11/50) | **90,0** (45/50) | 26,0 (13/50) | **-48,0 pp** ($8{,}43 \times 10^{-6}$) | **+6,0 pp** (`0,5488`, NS) |
| **`Sampled PKL`** (`K=8, mb=2`) | 74,0 (37/50) | **22,0** (11/50) | 84,0 (42/50) | 28,0 (14/50) | **-52,0 pp** ($2{,}56 \times 10^{-6}$) | **+6,0 pp** (`0,5078`, NS) |

*\*Cận trên nới lỏng cộng thêm các thẻ `invalid` vẫn chứa đúng số đáp án chuẩn (`+4 / +2 / +3`).*

- **Nguyên nhân suy giảm sâu (`-48` đến `-64 pp`, $p < 10^{-5}$):** Độ dài prompt tăng **1,63×** (`139,9 → 227,6` tokens) dưới tokenizer LLaDA, làm chặt trần 256 token và phát sinh lỗi ghép lệch mảnh âm tiết có dấu trong giải mã khuếch tán song song (`block_length = 32`); `31–34/50` câu mỗi mô hình parse được số nhưng sai kết quả.
- **Chuyển giao kỷ luật định dạng (`+6,0 pp` định hướng trên tiếng Việt):** Trái với tiếng Anh, cả hai adapter RL đều cao hơn `Base` `+6,0 pp` (chưa đạt ý nghĩa thống kê ở $n = 50$) nhờ loại bỏ đơn vị/lặp từ tiếng Việt trong `<answer>` (`Adapted Diffu-GRPO` giảm lỗi parse từ `10 → 5`, `5/7` ca sửa đúng là sửa format; `Sampled PKL` sửa `2` parse + `4` số học với mức trôi văn bản thấp `54,0%` vs. `88,0%`). Trên `3/50` câu tự chuyển mã sang lập luận tiếng Anh, `Base` và `Sampled PKL` đạt `2/3` (`66,7%`).

---

## 6. Trả lời RQ1–RQ3, Hạn chế và Hướng Phát triển

- **RQ1 (`Sampled PKL` vs. `Base`):** Dưới ngân sách 480 prompt trên T4 (`K = 8`, `266` bước cập nhật thật), `Sampled PKL` **không** làm tăng accuracy ròng so với `Base` (`73,50%` vs. `73,50%`, $\Delta = 0{,}00\text{ pp}$, McNemar $p = 1{,}000$), cải thiện nhẹ parse rate (`88,5% → 90,0%`), và làm thay đổi 51,5% văn bản gốc với số ca sửa đúng/bị hỏng cân bằng (`+13 / -13`, đa số từ sửa định dạng).
- **RQ2 (`Sampled PKL` vs. `Adapted Diffu-GRPO`):** Trên cùng dữ liệu, reward và ngân sách prompt, `Sampled PKL` cao hơn `Adapted Diffu-GRPO` **`+2,50 pp`** (`73,50%` vs. `71,00%`, McNemar $p = 0{,}5224$, chưa đạt ý nghĩa thống kê), đồng thời vượt trội về độ ổn định tối ưu (`0` vs. `2` FP16 skips, `0,00%` vs. tối đa `1,98%` PPO clip fraction, `17,3%` vs. `97,5%` bước bị grad-clip) và ít suy giảm suy luận hơn (`Acc | Parse OK`: `81,67%` vs. `78,45%`).
- **RQ3 (Đánh đổi chất lượng – chi phí):** `Sampled PKL` (`K = 8, mb = 2`) tốn thời gian pha tối ưu gấp **8,22×** mỗi nhóm tín hiệu (`34,28 s` vs. `4,17 s`), tương ứng tăng **+17,8%** tổng giờ train thuần (`11,30 h` vs. `9,59 h`) nhưng VRAM đỉnh **thấp hơn** (`10,85` vs. `11,08 GiB`). Ở ngân sách nhỏ, chi phí tăng nhẹ này đổi lấy cập nhật mượt hơn và tránh trượt chính sách kiểu mean-field, song cần quy mô bước lớn hơn để tạo bứt phá độ chính xác.

**Hạn chế (Limitations):**
1. **Một seed và khởi tạo LoRA $A$ độc lập giữa hai nhánh:** Mỗi nhánh chỉ chạy 1 lần (`seed = 42`); ngoài ra `scripts/train.py` (`run_llada_training`) chưa gọi `torch.manual_seed(cfg.run.seed)` trước `load_llada()`, khiến 2 nhánh có ma trận LoRA $A$ độc lập ($|r| \le 0{,}007$) dù chính sách khởi đầu trùng hệt nhau ($B = 0$). Do đó chưa tách riêng hoàn toàn tác động của estimator khỏi nhiễu khởi tạo.
2. **Ngân sách nhỏ và tín hiệu thưa:** Với $G = 2$ và reward nhị phân, chỉ `25,0%–27,7%` prompt có tín hiệu (`238–266` bước cập nhật thật, ~2,5% quy mô 10.000 bước của PADRE).
3. **Lệch độ dài train–eval và không có KL:** Train dùng `gen_length = 128` (`64` bước) và `kl_coef = 0,0`, còn eval dùng `gen_length = 256` (`128` bước).
4. **Độ lớn mẫu kiểm định và phạm vi benchmark / biến thể:** Với $N = 200$ câu test tiếng Anh (bán khoảng Wilson $\approx \pm 6{,}2\text{ pp}$), các chênh lệch dưới `~5–6 pp` khó đạt ý nghĩa thống kê. Huấn luyện RL giới hạn ở GSM8K tiếng Anh (`vi_gsm8k` không dùng để train do 40,6% prompt vượt 200 token dưới tokenizer LLaDA ở E0; đánh giá mở rộng zero-shot `Vi-GSM8K-50` ở Mục 5.2 có cỡ mẫu $n = 50$) và cô lập đúng cặp `Sampled PKL` vs. `Adapted Diffu-GRPO` (`p_mask_prompt = 0`), chưa mở rộng sang `PKL+ / PKL-U / PKL-T` do ràng buộc ngân sách (~16 h GPU/biến thể) và hiện tượng rò rỉ chú ý nhiều tầng của chuỗi mở rộng (theo [`06_MASTER_DESIGN.md`](../phase_1/06_MASTER_DESIGN.md)).

**Hướng cải tiến dựa trên bằng chứng (Future Work):**
1. Cố định `torch.manual_seed` trước `get_peft_model` và chạy lặp nhiều seed ($\ge 3$ seed) để tách bạch ảnh hưởng của estimator.
2. Khắc phục suy giảm gradient do *near-certainty* trong `Sampled PKL` bằng **lấy mẫu vị trí theo độ bất định / entropy** (ưu tiên các vị trí có $p(y_i \mid y_{-i}, x)$ thấp thay vì lấy đều trên `89,5%` token gần chắc chắn), kết hợp hệ số KL nhỏ ($\beta > 0$) để chặn trượt chính sách ở `mean_field`.
3. Tăng kích thước nhóm ($G \ge 4$) và số prompt ($\ge 2.000$), hoặc tách thưởng định dạng khỏi thưởng đúng–sai để gradient RL tập trung vào lập luận số học thay vì sửa thẻ `<answer>`.

---

## 7. Gói Bàn giao Tiếng Anh cho Bài báo ACL (GĐ3 — Khóa số liệu)

> **Results & Analysis Summary (ACL Draft Block).** On the locked 200-question English GSM8K test subset (`test_200_seed42`, `gen_length=256`, `steps=128`, greedy decoding), untrained `LLaDA-8B-Instruct` (`Base`) achieves **73.50%** exact match (147/200; Wilson 95% CI `[66.98, 79.13]%`; parse rate `88.50%`). After 480 controlled RL training prompts on Tesla T4 GPUs (NF4 4-bit, rank-32 LoRA, `G=2`, `μ=2`, `kl_coef=0`), `Sampled PKL` (`K=8`, `microbatch_size=2`) preserves base accuracy at **73.50%** (147/200; $\Delta = 0.00\text{ pp}$, McNemar exact $p = 1.000$; parse rate `90.00%`) with zero FP16 overflow skips and zero PPO-clipped updates, whereas `Adapted Diffu-GRPO` (`mean_field`) drops to **71.00%** (142/200; $\Delta = -2.50\text{ pp}$ vs. `Base`, $p = 0.5515$; `-2.50 pp` vs. `Sampled PKL`, $p = 0.5224$; parse rate `90.50%`). Although no accuracy gap is statistically significant at this budget, paired trajectory analysis reveals clear behavioral divergence: `Adapted Diffu-GRPO` alters 82.0% of raw completions and loses 4.60 pp on parsed-valid accuracy (`83.05% → 78.45%`), driven by ~14× larger median gradient norms (`3.10`, `97.5%` clipped) and wider `μ=1` ratios (`[0.689, 1.688]`) under full-completion masking. In contrast, 89.5% of single-token-masked positions in `Sampled PKL` exhibit $p \ge 0.99$, yielding smoother updates (`median grad_norm = 0.217`, ratios `[0.938, 1.061]`), less trajectory drift (51.5% changed), and lower peak VRAM (`10.85` vs. `11.08 GiB`), at an 8.22× optimization cost per signal group (`34.28 s` vs. `4.17 s`) and +17.8% total pure training time (`11.30 h` vs. `9.59 h`). Transition decomposition further shows that 69%–75% of all RL corrections fix strict-parser formatting rather than arithmetic reasoning, underscoring the need for uncertainty-aware token sampling and larger update budgets in masked diffusion RL.

**Lệnh tái lập toàn bộ số liệu trên CPU (~1 giây):**
```bash
PYTHONPATH=src .venv/bin/python scripts/analyze_task_c.py \
  --base <DRIVE>/large_outputs/task_c_results/base.jsonl \
  --adapted <DRIVE>/large_outputs/task_c_results/adapted.jsonl \
  --sampled <DRIVE>/large_outputs/task_c_results/sampled.jsonl \
  --expected-ids <DRIVE>/datasets/gsm8k-main-prepared/test_200_seed42.jsonl
```
