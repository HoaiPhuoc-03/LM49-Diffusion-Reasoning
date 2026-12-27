# LM49 Giai đoạn 2 — Đánh giá Mở rộng Đa ngôn ngữ Zero-Shot (`EN → VI`) trên `Vi-GSM8K-50`

- **Thành viên thực hiện:** Nguyễn Hoài Phước (`24122022`), Phan Thế Phong (`24122009`), Nguyễn Nhân Kiệt (`24120357`), Quảng Đại Bảo Thi (`24122053`)
- **Mã nguồn khóa:** `main @ 6bc51fa3b4128e85355fea4eb0ca43c70bd98938` (không thay đổi `src/lm49/`, `scripts/generate_evaluation.py` hay `configs/model.yaml`)
- **Notebook thực nghiệm:** [`notebooks/phase2_eval_vi_gsm8k_kaggle.ipynb`](../../notebooks/phase2_eval_vi_gsm8k_kaggle.ipynb) · **Script kiểm toán CPU:** [`scripts/analyze_vi_transfer.py`](../../scripts/analyze_vi_transfer.py)
- **Tập dữ liệu khóa:** [`data/splits/vi_test_50_seed42.jsonl`](../../data/splits/vi_test_50_seed42.jsonl) · [`data/splits/vi_test_50_manifest.json`](../../data/splits/vi_test_50_manifest.json) · [Drive `datasets/vi-gsm8k-50/`](https://drive.google.com/drive/folders/1yfCJiqdmXnWh--YSx4Xbh8RWqG5Tf41B)
- **Kết quả đánh giá trên Drive:** [Drive `large_outputs/task_c_vi_results/`](https://drive.google.com/drive/folders/1SfJKKtYZcULIGL_tUfi0-0MEQD6iZXuc)

---

## 1. Động lực và Thiết kế Thí nghiệm

Để kiểm chứng khả năng chuyển giao đa ngôn ngữ của hậu huấn luyện học tăng cường (RL) trên mô hình ngôn ngữ khuếch tán (dLLM) sang tiếng Việt mà **không huấn luyện lại mô hình và không thay đổi bộ kết quả chính EN-200**, nhóm xây dựng tập kiểm thử song ngữ ghép cặp 1–1 **`Vi-GSM8K-50`** và đánh giá **zero-shot (`EN → VI`)** đúng 3 checkpoint chính thức đã khóa (`Base`, `Adapted Diffu-GRPO`, `Sampled PKL`).

### Quy trình tinh lọc và kiểm duyệt dữ liệu `Vi-GSM8K-50`
1. **Nguồn gốc cố định:** Tải tệp `vi_test.json` từ `hllj/vi_gsm8k` tại commit `ea73073230d47321ee7f3b7e54934b827e13237a` (SHA-256 `16e40d90d54121bb01106e5e85af79c9376e54cee082a5ef1667b62ffa2bdf94`) và ánh xạ 1–1 theo `source_index` với 200 câu trong `test_200_seed42.jsonl`.
2. **Lọc tự động:** Kiểm tra bảo toàn toàn bộ con số và đáp án chuẩn giữa bản tiếng Anh và tiếng Việt — `183/200` câu đạt (`17` câu bị loại do lệch số hoặc lỗi dịch số học); chuẩn hóa 3 câu có dấu thập phân/hàng nghìn kiểu Việt (`main/test/778, 1206, 629`).
3. **Kiểm duyệt thủ công:** Rà soát tuần tự các ứng viên theo thứ tự xáo trộn tất định `seed = 42`, loại minh bạch `6` câu có lỗi dịch máy làm sai nghĩa đề (`main/test/13, 1140, 257, 940, 1099, 313` — ghi chi tiết trong [`vi_test_50_manifest.json`](../../data/splits/vi_test_50_manifest.json)), khóa đủ **`50` câu sạch** sắp theo `source_index`.
4. **Cố định tuyệt đối pipeline đánh giá:** Giữ nguyên system prompt tiếng Anh, cấu hình giải mã greedy (`gen_length = 256`, `steps = 128`, `block_length = 32`, `temperature = 0.0`, `cfg_scale = 0.0`, `remasking = low_confidence`, `seed = 42`) và bộ chấm số học chặt `src/lm49/evaluation/math_answers.py`.

---

## 2. Kiểm toán Toàn vẹn và Nguồn gốc (Provenance)

Phiên đánh giá chính thức chạy trên Kaggle `GPU T4 x2` ([Version 3](https://www.kaggle.com/code/hoaiphuoc03/lm49-phase2-eval-vi-gsm8k), tổng thời gian **`169,3 phút`** = `10.155,8s`, `0 lỗi`) và được kiểm toán độc lập trên CPU bằng [`scripts/analyze_vi_transfer.py`](../../scripts/analyze_vi_transfer.py):

| Hạng mục kiểm toán | Kết quả | Chi tiết xác minh |
| --- | --- | --- |
| Dữ liệu `vi_test_50_seed42.jsonl` | **PASS** | Raw SHA-256 `714d632402683bfff8b020bf922e2f13ac3bf386dc325d42e438f4399ebc764d` · Canonical `1b9434ef81fd8a56bcf93119d44f18dc1135f34770c2cb296e1c48743fddb37f` |
| Khớp `code_sha256` với đánh giá EN-200 | **PASS (5/5 × 3)** | `code_sha256_match_en = true` cho cả 3 checkpoint |
| Khớp `adapter_sha256` chính thức | **PASS** | `mean_field`: `4a96e39cb2741df7...91cdf` · `sampled_pkl`: `ee2c2585ed8a1a05...bae93` |
| Khớp cấu hình giải mã (`generation`) | **PASS** | `generation_match_en = true` trên toàn bộ 150 bản ghi |
| Chấm lại độc lập trên CPU | **PASS (0/150)** | `0` sai lệch giữa điểm ghi trên Kaggle và bộ chấm cục bộ |
| Token `[MASK]` sót (`leftover_masks`) | **PASS (0/150)** | `0` trên cả 150 bản ghi |
| Gói kết quả `task_c_vi_results.zip` | **PASS** | `105.515 bytes` (`103,0 KiB`), SHA-256 `6d5b3c690c55e9257763e1fbefe9321f835ad3f39fb94e431b3dbdb57025632c` |

---

## 3. Kết quả Định lượng

### 3.1. So sánh Song ngữ (`EN-200`, `EN-50`, `VI-50`) và Độ sụt Chuyển giao

| Checkpoint | `EN-200` (Chính thức) | `EN-50` (Cặp gốc, Wilson 95% CI) | `VI-50` (Zero-Shot, Wilson 95% CI) | `VI-50` Parse Rate | `VI-50` Acc \| Parse OK | `VI-50` Cận trên nới lỏng\* | Độ sụt `EN-50 → VI-50` (Boot 95% CI) | Exact McNemar $p$ (`VI` vs `EN`) | Tốc độ `EN → VI` (s/câu) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Base`** (`LLaDA-8B-Instruct`) | `73,50%` (147/200) | `80,0%` (40/50) `[67,0; 88,8]` | **`16,0%`** (8/50) `[8,3; 28,5]` | `80,0%` (40/50) | `20,0%` (8/40) | `24,0%` (12/50) | **−64,0 pp** `[-76,0; -50,0]` (`+0/-32`) | **$4{,}66 \times 10^{-10}$** | `71,8 → 93,5` (`+30,4%`) |
| **`Adapted Diffu-GRPO`** (`mean_field`) | `71,00%` (142/200) | `70,0%` (35/50) `[56,3; 80,9]` | **`22,0%`** (11/50) `[12,8; 35,2]` | **`90,0%`** (45/50) | `24,4%` (11/45) | `26,0%` (13/50) | **−48,0 pp** `[-64,0; -30,0]` (`+3/-27`) | **$8{,}43 \times 10^{-6}$** | `82,1 → 103,4` (`+25,9%`) |
| **`Sampled PKL`** (`K=8, mb=2`) | `73,50%` (147/200) | `74,0%` (37/50) `[60,5; 84,1]` | **`22,0%`** (11/50) `[12,8; 35,2]` | `84,0%` (42/50) | **`26,2%`** (11/42) | `28,0%` (14/50) | **−52,0 pp** `[-68,0; -34,0]` (`+3/-29`) | **$2{,}56 \times 10^{-6}$** | `85,6 → 83,0` (`-3,0%`) |

*\*Cận trên nới lỏng: tính thêm các câu có `parse_status = invalid` nhưng bên trong `<answer>...</answer>` vẫn chứa đúng đáp án chuẩn (`+4` ở `Base`, `+2` ở `Adapted Diffu-GRPO`, `+3` ở `Sampled PKL`).*

### 3.2. So sánh Ghép cặp giữa 3 Mô hình trên `Vi-GSM8K-50` ($n = 50$)

| Cặp so sánh (`A` vs. `B`) | Cùng đúng | Cùng sai | `A` sửa đúng (Parse / Số học) | `A` tụt sai (Parse / Số học) | $\Delta$ (pp) | Paired Boot 95% CI (pp) | Exact McNemar $p$ | Tỉ lệ đổi raw text |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Adapted Diffu-GRPO` vs. `Base`** | `4` | `35` | **`7`** (`5` parse / `2` số học) | `4` (`1` parse / `3` số học) | **+6,0** | `[-6,0; +20,0]` | `0,5488` (NS) | `44/50` (`88,0%`) |
| **`Sampled PKL` vs. `Base`** | `5` | `36` | **`6`** (`2` parse / `4` số học) | `3` (`2` parse / `1` số học) | **+6,0** | `[-6,0; +18,0]` | `0,5078` (NS) | `27/50` (`54,0%`) |
| **`Sampled PKL` vs. `Adapted Diffu-GRPO`** | `6` | `34` | `5` (`1` parse / `4` số học) | `5` (`1` parse / `4` số học) | **0,0** | `[-12,0; +12,0]` | `1,0000` (NS) | `45/50` (`90,0%`) |

*Ghi chú: NS = chưa đạt ý nghĩa thống kê ở ngưỡng $\alpha = 0{,}05$ do cỡ mẫu $n = 50$.*

---

## 4. Phân tích Cơ chế và Phân loại Lỗi Tiếng Việt

| Checkpoint | Đúng | Tổng sai | Lỗi parse (có số chuẩn trong thẻ) | Lỗi parse (hỏng/sai hoàn toàn) | Parse OK nhưng **sai giá trị số** | Trong đó chạm trần độ dài (`end_index >= 254`) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Base`** | `8` | `42` | `4` | `6` | `32` | `19/32` (`32/50` toàn tập) |
| **`Adapted Diffu-GRPO`** | `11` | `39` | `2` | `3` | `34` | `25/34` (`35/50` toàn tập) |
| **`Sampled PKL`** | `11` | `39` | `3` | `5` | `31` | `20/31` (`31/50` toàn tập) |

**Bốn phát hiện cốt lõi:**
1. **Độ phân mảnh tokenizer tăng `1,63×` (`139,9 → 227,6` prompt tokens):** Dấu thanh tiếng Việt bị tách thành nhiều mảnh BPE, vừa làm tăng độ trễ suy luận trên `Base` (`+30,4%`) và `Adapted Diffu-GRPO` (`+25,9%`), vừa thu hẹp mạnh dung lượng lập luận hiệu dụng trong trần sinh cố định `256` token (`31–35/50` lời giải dừng tại `end_index >= 254`).
2. **Ghép lệch mảnh âm tiết có dấu — đặc thù của giải mã khuếch tán song song (`block_length = 32`):** Việc bỏ mặt nạ đồng thời theo độ tự tin trên các mảnh subword tiếng Việt tạo ra nhiều lỗi ghép âm tiết (`"ột nửa"`, `"Nhên"`, `"Hủi kết bản"`, `"Tììm"`, `"tổng sốống"`, `"Con ch{3}"`), kéo theo `31–34/50` câu sai số học ngay cả khi parse thành công (`19/50` bài cả 3 mô hình giải đúng ở EN nhưng cùng sai ở VI). Ngay ở cận trên nới lỏng, độ chính xác chỉ đạt `24,0%–28,0%`, xác nhận suy giảm suy luận thực sự là nguyên nhân chính.
3. **Chuyển giao kỷ luật định dạng từ RL tiếng Anh giải thích mức tăng định hướng `+6,0 pp` trên tiếng Việt:** Trên tiếng Việt, `Base` hay chèn đơn vị hoặc lặp chữ trong thẻ đáp án (`\boxed{1} giờ.`, `\boxed{270 viên bi bi bi bi}`, `\boxed{9000 đô la}`). `Adapted Diffu-GRPO` giảm một nửa số lỗi parse (`10 → 5`, `parse_rate 90,0%`; `5/7` ca vượt `Base` là sửa lỗi định dạng), còn `Sampled PKL` cải thiện cân bằng hơn (`2` parse + `4` số học, chỉ tụt `3`) trong khi giữ mức trôi văn bản thấp hơn nhiều (`54,0%` vs. `88,0%`), nhất quán với hành vi bảo thủ quan sát trên EN-200.
4. **Tín hiệu chuyển mã sang tiếng Anh ($n = 3$, mang tính chẩn đoán):** Cả 3 mô hình tự lập luận bằng tiếng Việt trên `46–47/50` câu; trên `3/50` câu tự chuyển mã sang tiếng Anh (`main/test/318`, `1093`, `1104`), `Base` và `Sampled PKL` đạt `2/3` (`66,7%`), cao hơn rõ rệt mức `12,8%–19,1%` khi lập luận bằng tiếng Việt.

---

## 5. Sáu Ví dụ Định tính Song ngữ Tiêu biểu

| ID (Gold) | Bản EN | Bản VI (`Base` / `Adapted` / `Sampled`) | Cơ chế minh họa |
| --- | --- | --- | --- |
| **`main/test/228`** (`1`) | Base ✓; RL ✗ (inv) | **Base**: `invalid` (`\boxed{1} giờ.`, ghép mảnh `"ột nửa"`) · **Adapted**: **✓** (`1`) · **Sampled**: **✓** (`1.0`) | **Chuyển giao định dạng:** Cả 2 RL adapter loại bỏ đơn vị `giờ.` khỏi `<answer>`. |
| **`main/test/262`** (`270`) | Cả 3 ✓ | **Base**: `invalid` (`\boxed{270 viên bi bi bi bi}`) · **Adapted**: **✓** (`270`) · **Sampled**: **✓** (`270`) | **Triệt tiêu lặp từ khuếch tán** trong thẻ đáp án nhờ phần thưởng định dạng RL. |
| **`main/test/114`** (`6`) | Cả 3 ✓ | **Base**: Sai (`300`, dừng sớm sau bước `1800/6`) · **Adapted**: **✓** (`6`) · **Sampled**: **✓** (`6`) | **Hoàn tất chuỗi suy luận đa bước:** Cả 2 RL adapter thực hiện đủ phép chia `300/50 = 6`. |
| **`main/test/120`** (`240`) | Cả 3 ✓ | **Base** & **Sampled**: Sai (`60`, bỏ bước `× 4 tuần/tháng`, lỗi `"Tììm"`, `"tổng sốống"`) · **Adapted**: Sai (`1200`) | **Sụp đổ suy luận đa ngôn ngữ:** Giải hoàn hảo bản EN nhưng cùng sai bản VI. |
| **`main/test/1205`** (`4`) | Cả 3 ✓ | **Base** & **Sampled**: `invalid` (chép đề rồi xuất `Con ch{3}`) · **Adapted**: **✓** (`8 + x = 12 → 4`) | **Hỏng token khuếch tán (`Con ch{3}`)** ở Base/Sampled, được Adapted khắc phục. |
| **`main/test/318`** (`123`) | Base/Adapted ✓; PKL ✗ | Cả 3 tự chuyển mã EN (`Let M represent...`): **Base** & **Sampled**: **✓** (`123`); **Adapted**: tính đúng `123` nhưng cắt `\boxed{123>` tại token 254 | **Lợi thế chuyển mã sang tiếng Anh** giảm nhiễu subword, nhưng vẫn bị giới hạn trần 256 token. |

---

## 6. Lệnh Tái lập Kiểm toán trên CPU

```bash
PYTHONPATH=src .venv/bin/python scripts/analyze_vi_transfer.py \
  --vi-ids data/splits/vi_test_50_seed42.jsonl \
  --vi-base <DRIVE>/large_outputs/task_c_vi_results/base_vi.jsonl \
  --vi-adapted <DRIVE>/large_outputs/task_c_vi_results/adapted_vi.jsonl \
  --vi-sampled <DRIVE>/large_outputs/task_c_vi_results/sampled_vi.jsonl \
  --en-base <DRIVE>/large_outputs/task_c_results/base.jsonl \
  --en-adapted <DRIVE>/large_outputs/task_c_results/adapted.jsonl \
  --en-sampled <DRIVE>/large_outputs/task_c_results/sampled.jsonl \
  --output-json outputs/results/vi_transfer_audit.json
```
