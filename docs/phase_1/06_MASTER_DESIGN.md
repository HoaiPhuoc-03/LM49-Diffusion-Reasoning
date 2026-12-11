# Task C – Master Design (LM49)

**Phụ trách** · Phước

**Trạng thái** · Cả bốn thành viên đã thống nhất thiết kế ngày 12/12/2026. GĐ1 hoàn thành.

LM49 sẽ khảo sát hậu huấn luyện LLaDA-8B-Instruct bằng sampled-position PKL trên GSM8K tiếng Anh. Thiết kế dùng checkpoint ban đầu làm mốc và adapted diffu-GRPO làm đối chứng hậu huấn luyện. Cả ba checkpoint được đánh giá trên cùng câu hỏi với cùng cách sinh và chấm đáp án.

| Hạng mục | Kết quả đến cuối GĐ1 | Việc cần làm trong GĐ2 |
| --- | --- | --- |
| **E5** | **Đang chờ kiểm chứng** | Xác nhận sampled PKL cập nhật được LoRA trên LLaDA-8B trong giới hạn GPU. Chốt cấu hình huấn luyện từ số đo này. |
| **Reward và evaluator** | **Đã kiểm tra trên 40 lời giải E3 bằng CPU** | Reward và evaluator khớp với đối chiếu thủ công trên 40/40 mẫu. Còn cần kiểm tra reward trong bước cập nhật E5. |
| **Ngân sách GPU của nhóm** | **Chưa chốt** | Chốt số prompt huấn luyện, số bước cập nhật, số câu test và các lượt thử bổ sung. |

## 1. Bài toán và căn cứ lựa chọn

Đầu vào là checkpoint masked diffusion và các đề toán có đáp án tham chiếu. Đầu ra gồm adapter LoRA, kết quả theo từng mẫu đánh giá và số đo chi phí. Ví dụ, nếu model trả lời bằng `<answer>10</answer>` và đáp án GSM8K là `#### 10`, cả hai được chuẩn hóa thành giá trị số 10 để chấm.

| Câu hỏi từ Task A | Cách trả lời ở GĐ2 |
| --- | --- |
| **RQ1.** Chất lượng suy luận thay đổi thế nào sau khi hậu huấn luyện bằng pseudo-likelihood? | So sánh **Base** và **Sampled PKL**. Đo mức thay đổi Numeric Exact Match và xem các ví dụ được sửa, vẫn sai hoặc mới sai. |
| **RQ2.** Phương pháp dựa trên pseudo-likelihood đạt kết quả thế nào so với một baseline khả thi? | So sánh **Sampled PKL** với **Adapted Diffu-GRPO** trên cùng thiết lập. Ghi rõ yếu tố nào phải thay đổi nếu hai cấu hình thực tế khác nhau. |
| **RQ3.** Mức thay đổi về chất lượng đi kèm chi phí huấn luyện ra sao? | Ghi thời gian, VRAM đỉnh và lượng công việc của từng lượt chạy trên cùng loại GPU. Tách thời gian rollout khỏi thời gian tính log-prob và cập nhật. |

| Thành viên | Bằng chứng GĐ1 và quyết định thiết kế |
| --- | --- |
| **Phước** | Task A xác định ba câu hỏi nghiên cứu. Task B đưa ra sampled-position PKL, đối chứng mean-field, objective với snapshot tại rollout và các tiêu chí E5. [Task A][task-a] · [Task B][task-b] |
| **Phong** | PoC báo cáo 19 kiểm thử CPU đạt. Mặt nạ ghép nhiều vị trí cho kết quả gần khớp với cách che từng token trên Transformer một tầng và có sai lệch trên hai tầng. Thiết kế chọn các đầu vào che từng token tường minh. PoC đã thử cập nhật trên mô hình nhỏ. [Phân tích PADRE][phong-review] · [Bằng chứng PoC][phong-poc] |
| **Kiệt** | Khảo sát đề xuất diffu-GRPO làm đối chứng có huấn luyện. Evaluator đã qua 6 unit test và 3 mẫu tổng hợp. Dùng Numeric Exact Match và parse rate làm độ đo. Bộ chấm dùng chung đã được đối chiếu trên 40 lời giải E3 ở mục 5. [Related Work][kiet-review] · [Bằng chứng evaluator][kiet-poc] |
| **Thi** | E2–E3 đã load LLaDA-8B và sinh lời giải trên T4. E4 đã cập nhật LoRA bằng diffu-GRPO. Với rank 32, hai lần cập nhật mỗi rollout và sinh từng lời giải, cấu hình `G=2`, 128 token đạt đỉnh 9,59 GiB. Cấu hình `G=4`, 128 token đạt 12,89 GiB. Kết quả này dùng để chọn cấu hình khởi đầu cho E5. [Khảo sát kỹ thuật][thi-survey] · [Báo cáo khả thi, mục 3–5][thi-report] |

Phạm vi tối thiểu gồm một model, một benchmark toán và hai estimator dùng chung pipeline. PKL-U là phương án dự phòng nếu sampled PKL vượt tài nguyên và phép đo trên cấu hình tương đương cho thấy PKL-U có lợi. PKL+, PKL-T, masked SFT bổ sung và các benchmark khác thuộc phạm vi mở rộng. Tiếng Việt và dữ liệu giữa kỳ đã được khảo sát. Theo E0 của Thi, 40,6% prompt train của `vi_gsm8k` vượt 200 token, so với 0,15% của GSM8K tiếng Anh trong thiết lập khảo sát. [Báo cáo khả thi, mục 0 và 5][thi-report]

## 2. Model, dữ liệu và đối chứng

- **Model** · Dùng `GSAI-ML/LLaDA-8B-Instruct` tại revision `08b83a6feb34df1a6011b80c3c00c7563e963b07`, theo E4. Bản huấn luyện dùng NF4 4-bit, compute FP16 trên T4 và LoRA rank 32, alpha 64, gắn vào `q_proj`, `k_proj`, `v_proj` và `up_proj`. Ghi phiên bản PyTorch, CUDA, Transformers, PEFT và bitsandbytes khi chạy. [Cấu hình và kết quả E4][thi-e4]
- **Dữ liệu** · Dùng `openai/gsm8k` cấu hình `main`. Ghi revision và ID ổn định của từng mẫu. Giữ 20 ID dev của lượt E3 chính để kiểm tra pipeline và loại chúng khỏi tập dùng huấn luyện. Nếu cần mở rộng dev, lấy thêm từ train, lưu danh sách ID và loại các ID đó khỏi train. Giữ test cho đánh giá cuối. [Báo cáo khả thi, mục 4][thi-report]
- **Prompt** · Dùng chung chat template, yêu cầu model đưa đáp án trong thẻ `<answer>` và giới hạn prompt giữa hai phương pháp huấn luyện. Lưu riêng completion để chấm. Chỉ đưa đề bài vào prompt. Đáp án tham chiếu được giữ trong trường riêng cho reward hoặc evaluator.
- **Adapted Diffu-GRPO** · Dùng estimator mean-field một bước với completion bị che toàn bộ. Khởi tạo từ LLaDA-8B-Instruct và dùng cùng vòng lặp RL với sampled PKL. Đặt xác suất che prompt bằng 0 và dùng reward đúng–sai cho cả hai. Gọi đây là adapted diffu-GRPO vì d1 gốc dùng thiết lập checkpoint, reward và che prompt khác. [Khảo sát kỹ thuật, mục 2][thi-survey]

## 3. Kiến trúc và giao diện

```mermaid
flowchart TD
    Train["Đề bài từ GSM8K train"] --> Prompt["Tạo prompt"]
    Prompt --> Rollout["Sinh nhóm G lời giải"]
    Rollout --> Parse["Trích xuất và chuẩn hóa đáp án"]
    Parse --> Reward["Reward và advantage theo nhóm"]
    Rollout --> Mask["Tạo đầu vào che token theo estimator"]
    Mask --> Old["Lưu old_logp tại rollout"]
    Mask --> Current["Tính log-prob của policy hiện tại"]
    Old --> Loss["Clipped policy loss"]
    Current --> Loss
    Reward --> Loss
    Loss --> Update["Backward và cập nhật LoRA"]
    Update --> Rollout
    Update --> EvalGen["Sinh lời giải để đánh giá"]
    Base["Checkpoint ban đầu"] --> EvalGen
    HeldOut["Đề bài từ dev hoặc test giữ riêng"] --> EvalGen
    EvalGen --> Eval["Dùng chung parser, chấm và lưu kết quả theo ID"]
```

| Module | Đầu vào | Đầu ra và quy ước |
| --- | --- | --- |
| Dữ liệu và prompt | Dataset, split, danh sách ID, cấu hình tokenizer | `sample_id`, `question`, `reference`, `prompt_ids`. `reference` được giữ ngoài input của model. |
| Rollout | Model, prompt và thiết lập sinh | Nhóm `G` completion. Mỗi completion có ID trong nhóm, text, token IDs và mask đánh dấu phần nội dung hợp lệ. |
| Parser và reward | Completion text và đáp án tham chiếu được parse riêng | Đáp án chuẩn hóa hoặc trạng thái parse lỗi. Reward `1` khi đúng, `0` khi sai hoặc parse lỗi. Advantage có một giá trị trên mỗi completion. |
| Estimator | Prompt, completion, vị trí và target token | Mỗi log-prob gắn với ID completion và vị trí tuyệt đối trong chuỗi prompt–completion. Lưu `old_logp` cùng vị trí và target để tái sử dụng. |
| Loss và trainer | `old_logp`, log-prob hiện tại, advantage, mask hợp lệ | Loss, thống kê ratio và clipping, gradient norm, adapter LoRA và số đo tài nguyên. |
| Evaluator | Checkpoint hoặc adapter, ID và cấu hình sinh đã lưu | Bản ghi mỗi mẫu gồm ID, completion, đáp án chuẩn hóa, trạng thái parse và đúng/sai. Tổng hợp metric trên toàn bộ ID đã định. |

## 4. Pipeline huấn luyện

1. **Sinh và chấm.** Với mỗi prompt, sinh `G` lời giải bằng policy hiện tại. Chuẩn hóa reward trong từng nhóm bằng cách trừ trung bình và chia cho độ lệch chuẩn với hệ số ổn định mẫu số. Nhóm có reward đồng nhất nhận advantage bằng 0. Ghi số nhóm có cả lời giải đúng và sai để theo dõi tín hiệu học.
2. **Tạo đầu vào cho estimator.** Với sampled PKL, lấy đều `min(K, L)` vị trí khác nhau từ `L` token nội dung hợp lệ. Mỗi vị trí có một bản sao riêng của chuỗi và chỉ token target ở vị trí đó được thay bằng mask. Prompt, padding, EOS và các token đặc biệt nằm ngoài tập lấy mẫu. Với mean-field, che toàn bộ phần nội dung completion và đọc logits tại các vị trí hợp lệ. Cả hai estimator lấy log-softmax tại đúng vị trí và dùng ID token gốc để lấy log-prob.
3. **Cố định dữ liệu rollout.** Tính `old_logp` khi policy còn ở trạng thái đã sinh rollout. Giữ nguyên completion, reward, advantage, vị trí, mask, target và `old_logp` trong các lần dùng lại rollout. Tính lại log-prob policy hiện tại để gradient đi qua model đang cập nhật.
4. **Cập nhật LoRA.** Tính ratio $\rho_i=\exp(\ell_{\theta,i}-\ell_{\mathrm{old},i})$ và loss tại mỗi vị trí $-\min(\rho_i A,\operatorname{clip}(\rho_i,1-\epsilon,1+\epsilon)A)$, với $A$ là advantage của completion. Lấy trung bình theo vị trí hợp lệ trong từng completion rồi lấy trung bình qua các completion hợp lệ. Ghi số completion rỗng bị loại khỏi loss. Nếu cả batch rỗng, bỏ bước cập nhật và ghi lý do.

Objective của LM49 dựa trên Task B. Mẫu số của ratio là xác suất có điều kiện do snapshot của policy tại rollout tính. Nếu thử KL, dùng policy tham chiếu đóng băng riêng và tính KL trên phân phối vocabulary ở cùng ngữ cảnh che. Trong E5 đặt hệ số KL và weight decay bằng 0 để xác nhận thay đổi trọng số đến từ tín hiệu reward. [Task B, mục 3 và 5][task-b]

## 5. Kiểm tra reward và E5

**Reward và evaluator — Đã kiểm tra trên CPU với 40 lời giải E3.** [Bộ chấm dùng chung][shared-scorer] đọc gold từ phần sau `####` và trích đáp án dự đoán từ completion. Bộ chấm hỗ trợ thẻ `<answer>`, `\boxed{...}`, nhãn đáp án cuối và dòng số đứng riêng ở cuối. Hai cách viết cùng giá trị số được chấm như nhau. Đáp án rỗng, mâu thuẫn hoặc không hợp lệ nhận reward 0 và vẫn nằm trong mẫu số tính accuracy.

Đợt kiểm tra dùng 20 câu dev với hai cấu hình sinh. Đáp án model được đối chiếu thủ công với [bảng đáp án đã rà][e3-manual] và gold ghi trong snapshot E3 của Thi. Reward và evaluator khớp với đối chiếu thủ công ở **40/40 lời giải**. Riêng mẫu `g256:6404` có đáp án `<answer>10</answer>`, bộ chấm chuẩn hóa thành `10` và trả reward `1`. [Lời giải E3, cấu hình 256 token][thi-e3]

| Cấu hình sinh | Trích được đáp án | Đúng theo gold E3 |
| --- | ---: | ---: |
| 128 token | 20/20 | 14/20 |
| 256 token | 20/20 | 17/20 |
| **Tổng** | **40/40** | **31/40** |

Kết quả trên kiểm tra phần chấm đáp án của các lời giải E3 đã lưu. Tám unit test đạt, gồm số âm, dấu phân cách hàng nghìn, phân số tương đương số thập phân, đáp án trống và đáp án mâu thuẫn. Chạy lại bằng hai lệnh sau từ thư mục gốc repo. Script đọc snapshot E3 từ commit của Thi và ghi báo cáo từng mẫu vào `poc/results/e3_scoring_audit.json`. [Mã đối chiếu E3][e3-audit]

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 poc/scripts/audit_e3_math.py
```

**E5 — Đang chờ kiểm chứng trong lượt chạy đầu GĐ2.** Cần chạy sampled PKL trên LLaDA-8B để xác nhận bộ chấm tạo đúng reward cho rollout và reward đi qua advantage, loss và bước cập nhật LoRA. Dùng 1 T4 với NF4 4-bit, FP16 và LoRA rank 32. Cấu hình khởi đầu dùng `G=2`, `K=1`, `μ=2`, sinh từng lời giải, tối đa 128 token, 64 bước khử nhiễu và block 32. Đây là cấu hình smoke test dựa trên E4. Dùng các prompt dev đã lưu và ghi cả các nhóm reward đồng nhất. [Cấu hình và kết quả E4][thi-e4]

| Kiểm tra | Điều kiện đạt |
| --- | --- |
| Mask và log-prob | Mỗi đầu vào sampled PKL che đúng target. Đổi ID target tại vị trí bị che giữ nguyên input sau khi che và logits trong ca kiểm thử xác định. Điểm được lấy từ log-softmax tại ID target tương ứng. Thêm padding giữ nguyên log-prob và loss của các vị trí hợp lệ trong dung sai số. |
| Tín hiệu reward | Có ít nhất một nhóm completion do model sinh nhận reward khác nhau. Loss hữu hạn, gradient trước clipping hữu hạn và khác 0, optimizer thực hiện bước cập nhật và ít nhất một tham số LoRA thay đổi. |
| Dùng lại rollout | Hai lần tính loss dùng cùng vị trí, target và `old_logp`. Kiểm tra clipping bằng ca có ratio vượt ngưỡng cho cả advantage dương và âm. |
| Tài nguyên | Hoàn thành từ rollout đến cập nhật trên GPU thử nghiệm. Ghi revision, seed, cấu hình, VRAM đỉnh và thời gian sinh, tính log-prob, backward và optimizer. |

Nếu E5 gặp OOM, đo pha gây OOM và chia microbatch log-prob khi phù hợp. Nếu thiếu nhóm reward khác nhau, rà parser và chạy thêm prompt dev, rồi chỉ tăng `G` khi còn đủ VRAM. Nếu sampled PKL vẫn vượt ngân sách, thử PKL-U với tập vị trí `U` được che đồng thời và so chi phí trên cấu hình tương đương. Nếu cả hai chưa cập nhật được bằng pseudo-likelihood, ghi trạng thái chưa đạt và lưu bằng chứng để nhóm quyết định hướng tiếp theo.

## 6. Đánh giá, ngân sách và nghiệm thu GĐ2

| Lượt chạy | Checkpoint đưa vào đánh giá | Mục đích |
| --- | --- | --- |
| **Base** | LLaDA-8B-Instruct ban đầu | Mốc trước hậu huấn luyện cho RQ1 |
| **Adapted Diffu-GRPO** | Cùng checkpoint ban đầu và adapter huấn luyện với estimator mean-field | Đối chứng hậu huấn luyện cho RQ2 và RQ3 |
| **Sampled PKL** | Cùng checkpoint ban đầu và adapter huấn luyện với estimator che từng vị trí | Đo chất lượng và chi phí của phương pháp chính |

Chọn cấu hình và checkpoint bằng dev. Trước khi đánh giá cuối, cố định danh sách ID test bằng seed và dùng chung prompt, decoding, số bước khử nhiễu, độ dài sinh và parser cho cả ba checkpoint. Ưu tiên cấu hình đánh giá E3 với 256 token, 128 bước khử nhiễu và block 32 để lập dự toán. Trên 20 câu dev, E3 ghi nhận 14/20 câu đúng ở 128 token và 17/20 ở 256 token. Quy mô mẫu này phục vụ kiểm tra và dự toán. [Báo cáo khả thi, mục 4][thi-report]

**Ngân sách GPU của nhóm — Chưa chốt.** Dùng 200 câu test làm mốc dự toán. Với tốc độ E3 ở 256 token là 74,39 giây/câu, một checkpoint cần khoảng 4,13 giờ GPU và ba checkpoint cần khoảng 12,4 giờ GPU để đánh giá. Đây là ngoại suy từ dev, tính riêng thời gian sinh. Cộng thêm E5, huấn luyện, thiết lập môi trường và thời gian chạy lại khi lập lịch. Chốt số câu test, số prompt huấn luyện và số lần cập nhật sau khi biết giờ GPU thực có và số đo E5. [Báo cáo khả thi, mục 4 và 6][thi-report]

| Hạng mục nghiệm thu GĐ2 | Đầu ra để kiểm tra |
| --- | --- |
| Tái lập được | Cấu hình chạy, seed, revision model và dữ liệu, ID train/dev/test, checkpoint hoặc adapter và hướng dẫn chạy lại. |
| Huấn luyện có đối chứng | Có log cập nhật policy của hai phương pháp. Báo cáo cùng ngân sách huấn luyện đã chọn, kèm số prompt, số completion, số optimizer step, thời gian và VRAM. Nếu thiếu đối chứng, ghi rõ RQ2 còn mở. |
| Đánh giá nhất quán | Bảng Numeric Exact Match với mẫu số là toàn bộ ID test, parse rate và điểm theo từng ID. Completion rỗng hoặc parse lỗi được tính sai. Ghi phạm vi test và số seed thực tế. |
| Phân tích định tính | Ví dụ ghép theo cùng ID cho các nhóm lỗi được sửa, lỗi còn lại và lỗi mới. Tách lỗi trích đáp án, lỗi định dạng, lỗi do giới hạn độ dài và lỗi suy luận hoặc tính toán. |

Lưu tài liệu kỹ thuật, mã và cấu hình trên GitHub. Lưu dữ liệu, checkpoint và kết quả lớn trên Drive nhóm. Trong lượt thử đầu GĐ2, nhóm thực hiện E5, đo thời gian và VRAM rồi chọn quy mô huấn luyện và đánh giá theo số giờ GPU thực tế. Mức thay đổi Numeric Exact Match là kết quả cần đo của LM49. Tiêu chí nghiệm thu là phép so sánh có thể tái lập và có đủ bằng chứng cho kết luận được đưa ra.

[task-a]: https://github.com/HoaiPhuoc-03/LM49-Diffusion-Reasoning/blob/228dbe1ea9dff6ae0f21037c5056035e8396b924/docs/phase_1/01_PROBLEM_DEFINITION.md
[task-b]: https://github.com/HoaiPhuoc-03/LM49-Diffusion-Reasoning/blob/228dbe1ea9dff6ae0f21037c5056035e8396b924/docs/phase_1/04_SOLUTION_DESIGN.md
[phong-review]: https://github.com/HoaiPhuoc-03/LM49-Diffusion-Reasoning/blob/a1385aad25a9977819db925b4ce3e81fcebd968f/docs/phase_1/02A_PADRE_REVIEW.md
[phong-poc]: https://github.com/HoaiPhuoc-03/LM49-Diffusion-Reasoning/blob/a1385aad25a9977819db925b4ce3e81fcebd968f/poc/PADRE_POC_EVIDENCE.md
[kiet-review]: https://github.com/HoaiPhuoc-03/LM49-Diffusion-Reasoning/blob/b5c665c79bf4a6a7ea15e869f1680bcaed7ff78c/docs/phase_1/02B_RELATED_WORK.md
[kiet-poc]: https://github.com/HoaiPhuoc-03/LM49-Diffusion-Reasoning/blob/b5c665c79bf4a6a7ea15e869f1680bcaed7ff78c/poc/RELATED_WORK_EVAL_SMOKE.md
[thi-survey]: https://github.com/HoaiPhuoc-03/LM49-Diffusion-Reasoning/blob/0e47f5a752b2999ad8e5c1d018ff58c7318bad81/docs/phase_1/03_TECHNICAL_SURVEY.md
[thi-report]: https://github.com/HoaiPhuoc-03/LM49-Diffusion-Reasoning/blob/0e47f5a752b2999ad8e5c1d018ff58c7318bad81/docs/phase_1/05_FEASIBILITY_REPORT.md
[thi-e3]: https://github.com/HoaiPhuoc-03/LM49-Diffusion-Reasoning/blob/0e47f5a752b2999ad8e5c1d018ff58c7318bad81/poc/evidence/run_20261211T0053Z/e3_generations_g256_s128_b32.json
[thi-e4]: https://github.com/HoaiPhuoc-03/LM49-Diffusion-Reasoning/blob/0e47f5a752b2999ad8e5c1d018ff58c7318bad81/poc/evidence/e4_run_20261211T0316Z/e4_summary.json
[shared-scorer]: ../../src/lm49/evaluation/math_answers.py
[e3-manual]: ../../poc/fixtures/e3_manual_answers.json
[e3-audit]: ../../poc/scripts/audit_e3_math.py
