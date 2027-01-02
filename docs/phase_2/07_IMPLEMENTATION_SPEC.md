# LM49 GĐ2 — Phân công code

**Khởi động ngày 14/12/2026** · **Hạn chung 23:59 ngày 24/12/2026** · [Master Design](../phase_1/06_MASTER_DESIGN.md)

[![Lộ trình GĐ2 dự kiến. Nhóm bàn giao code ngày 16/12, tích hợp ngày 17/12 và chạy E5 ngày 18/12. Nếu E5 đạt, nhóm huấn luyện và đánh giá từ 19 đến 23/12 trước khi bàn giao ngày 24/12.](assets/lm49-gd2.png)](assets/lm49-gd2.png)

## 1. Ai sửa file nào?

Mỗi người chỉ sửa file dưới tên mình. Cần đổi hàm của bạn khác thì trao đổi trước để cả hai bên gọi đúng.

```text
LM49/
├── Phước — Trainer và tích hợp
│   ├── src/lm49/training/   trainer.py, advantages.py, checkpoint.py, rewards.py
│   ├── src/lm49/utils/      config.py
│   ├── scripts/             train.py
│   ├── configs/             e5.yaml, train.yaml
│   ├── tests/               test_phuoc_*.py
│   └── docs/phase_2/        07_IMPLEMENTATION_SPEC.md, EXPERIMENT_PROTOCOL.md,
│                            RESULTS_AND_ANALYSIS.md
├── Phong — Thuật toán và loss
│   ├── src/lm49/methods/    sampled_pkl.py, mean_field.py, scoring.py, policy_loss.py
│   ├── tests/               test_phong_*.py
│   └── docs/phase_2/        METHOD_CHECKS.md
├── Kiệt — Dữ liệu và đánh giá
│   ├── src/lm49/datasets/   gsm8k.py
│   ├── src/lm49/evaluation/ paired.py, math_answers.py, evaluate_math.py
│   ├── scripts/             prepare_data.py, evaluate.py, compare_runs.py
│   ├── configs/             data.yaml, eval.yaml
│   ├── tests/               test_kiet_*.py
│   └── docs/phase_2/        EVALUATION.md
└── Thi — Model và GPU
    ├── src/lm49/models/     llada.py, generation.py
    ├── src/lm49/utils/      gpu_metrics.py
    ├── configs/             model.yaml
    ├── notebooks/           verification/verify_runtime_t4.ipynb
    ├── requirements-gpu.txt
    ├── tests/               test_thi_*.py
    └── docs/phase_2/        E5_AND_RUNTIME.md
```

Phước lo các file chung của repo. Giữ nguyên `poc/`. Dùng lại `rewards.py`, `math_answers.py` và `evaluate_math.py` từ GĐ1, chỉ sửa khi có lỗi.

## 2. Làm gì khi chưa có code của nhau?

| Người | Tự làm và kiểm tra trên nhánh riêng |
|---|---|
| Phước | Dùng hai lời giải giả, một đúng và một sai. Thử trainer với hàm loss giả có gradient. |
| Phong | Dùng model nhỏ trên CPU để kiểm tra vị trí che, xác suất token và loss. |
| Kiệt | Dùng GSM8K và 40 lời giải E3 để thử tách dữ liệu, chấm và so sánh theo ID. |
| Thi | Dùng notebook E4 để thử nạp LLaDA, sinh hai lời giải và lưu, nạp lại LoRA. |

## 3. Ghép code thế nào?

Phước nối các hàm trong `scripts/train.py`. Mỗi đề sinh `G` lời giải (E5 dùng `G=2`).

```text
Kiệt   build_prompt()        → sample_id, prompt_ids, reference (chỉ để chấm)
  ↓
Thi    generate_group()      → mỗi lời giải có completion_id, text, token_ids, content_mask
  ↓
Phước  math_reward()         → điểm từng lời giải (1 đúng, 0 sai hoặc lỗi đọc đáp án)
       group_advantages()    → advantages theo thứ tự lời giải
       Đóng gói batch        → input_ids, attention_mask, valid_mask
  ↓
Phong  build_plan()          → vị trí che, mask và token đích
       score_plan()          → old_logp, current_logp qua forward_logits() của Thi
       compute_policy_loss() → loss
  ↓
Phước  update_once()         → backward, cập nhật LoRA và kiểm tra trọng số
```

**Phước lưu rollout** trước khi cập nhật, gồm batch, `rewards`, `advantages`, vị trí che, mask, token đích và `old_logp`. Khi dùng lại rollout, Phước giữ nguyên các dữ liệu này. Phong chỉ tính lại `current_logp` và loss.

**Thi chạy E5 trước (đang chờ kiểm chứng).** [Tiêu chí đầy đủ ở mục 5 của Master Design](../phase_1/06_MASTER_DESIGN.md#5-kiểm-tra-reward-và-e5).

- Có ít nhất một nhóm lời giải do model sinh nhận cả reward 0 và 1.
- Loss hữu hạn, gradient trước clipping hữu hạn và khác 0.
- Optimizer cập nhật thành công và ít nhất một trọng số LoRA thay đổi.
- Chạy trọn lượt trên một T4, ghi VRAM đỉnh và thời gian từng bước.

Khi E5 đạt, nhóm chốt quy mô theo giờ GPU thực có và chạy hai nhánh từ cùng model gốc.

```text
Model gốc
├── Base giữ nguyên ──────────────┐
├── Phong train Sampled PKL ──────┼── Kiệt chấm cùng bộ câu hỏi
└── Thi train Adapted Diffu-GRPO ─┘           ↓
                                   Phước tổng hợp điểm và chi phí
```
