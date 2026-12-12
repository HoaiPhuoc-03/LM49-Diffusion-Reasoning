# Task B – Solution Design (LM49)

Task B trình bày căn cứ chọn phương pháp và mục tiêu huấn luyện để trả lời ba câu hỏi trong [Task A](01_PROBLEM_DEFINITION.md). [Master Design](06_MASTER_DESIGN.md) ghi cấu hình nhóm đã chốt cho GĐ2. E5 vẫn chờ kiểm chứng và ngân sách GPU của nhóm chưa chốt.

## 1. Câu hỏi thiết kế

| Câu hỏi | So sánh cần thực hiện |
| --- | --- |
| **RQ1.** Chất lượng suy luận thay đổi thế nào sau hậu huấn luyện? | So sánh checkpoint ban đầu với mô hình sau hậu huấn luyện bằng sampled PKL, trên cùng tập đánh giá và cùng cách sinh, chấm câu trả lời. |
| **RQ2.** Phương pháp dựa trên pseudo-likelihood đạt kết quả thế nào so với baseline khả thi? | Chạy thêm một baseline đã huấn luyện từ cùng checkpoint. Khi muốn đo riêng ảnh hưởng của estimator, giữ chung pipeline và chỉ đổi cách tính điểm. |
| **RQ3.** Mức thay đổi về chất lượng đi kèm chi phí nào? | Đo thời gian và VRAM đỉnh của vòng huấn luyện, gồm rollout, tính conditional và cập nhật tham số. Ghi rõ số lần cập nhật, số câu trả lời đã sinh và cấu hình phần cứng. |

## 2. Phương án chính và phương án dự phòng

Khi chọn phương án, nhóm kiểm tra pseudo-likelihood có tham gia cập nhật tham số, PoC có chạy trong ngân sách thực tế và baseline có đủ tương đồng để diễn giải kết quả. Bằng chứng đến từ ba nhánh nghiên cứu của nhóm.

| Phương án | Vai trò | Bằng chứng cần có |
| --- | --- | --- |
| **Sampled PKL** | Phương án chính. Chọn một số vị trí trong completion và tạo một ngữ cảnh che đúng một token cho mỗi vị trí. | Conditional đúng vị trí, policy loss tạo gradient từ reward và một bước cập nhật LoRA trên LLaDA-8B-Instruct. |
| **PKL-U** | Phương án dự phòng về chi phí. Che đồng thời một tập vị trí $U$ và dùng cùng ngữ cảnh $y_{-U}$ để dự đoán các token của block. | Kiểm tra mask riêng cho block và đo chênh lệch runtime hoặc VRAM so với sampled PKL trên cùng cấu hình. |
| **Adapted Diffu-GRPO** | Đối chứng huấn luyện dùng xấp xỉ mean-field một bước với phần nội dung completion bị che toàn bộ. Khởi tạo từ checkpoint Instruct và chạy RL trực tiếp. | E4 đã kiểm tra bước cập nhật diffu-GRPO trên một T4. Phép so sánh GĐ2 dùng cùng checkpoint, vòng lặp RL và reward với Sampled PKL. |
| **PKL-T và VRPO** | PKL-T là hướng mở rộng khi thu được thứ tự unmask. VRPO là công trình liên quan về giảm phương sai khi ước lượng likelihood dựa trên ELBO cho preference optimization. | Chỉ thêm vào thực nghiệm khi phục vụ câu hỏi cụ thể và phù hợp ngân sách. |

Cấu hình đã chốt dùng LLaDA-8B-Instruct và GSM8K tiếng Anh cấu hình `main`. Trên T4, hai phương pháp huấn luyện dùng chung trọng số lượng tử hóa NF4 4-bit, compute FP16 và LoRA rank 32. E5 sẽ đo chi phí của Sampled PKL trên cấu hình này. [Master Design](06_MASTER_DESIGN.md#2-model-dữ-liệu-và-đối-chứng) · [Model card LLaDA][llada] · [GSM8K][gsm8k]

Repo `dllm-reasoning/d1` cung cấp mã nguồn d1, gồm masked SFT, diffu-GRPO và evaluation. PADRE dẫn repo này làm nguồn tham chiếu thực nghiệm. [PADRE, §5][padre] · [Mã nguồn d1][d1]

Nếu sampled PKL và PKL-U đều chưa chạy được bước cập nhật, ghi rõ bằng chứng và trạng thái chưa đạt của phương án pseudo-likelihood. Có thể báo cáo kết quả chạy thử d1 và phép đo pseudo-likelihood để hỗ trợ chẩn đoán. Tiêu chí của LM49 vẫn là dùng pseudo-likelihood trong cập nhật tham số.

## 3. Kiến trúc và objective

```mermaid
flowchart TD
    Data["Prompt từ tập train"] --> Rollout["Sinh G câu trả lời cho mỗi prompt"]
    Rollout --> Reward["Chấm đáp án và chuẩn hóa reward trong nhóm"]
    Rollout --> Mask["Lấy mẫu vị trí và tạo input che một token"]
    Mask --> Current["Tính điểm conditional của policy hiện tại"]
    Mask --> Old["Lưu điểm conditional của policy tại rollout"]
    Current --> Loss["Policy loss dựa trên conditional"]
    Old --> Loss
    Reward --> Loss
    Loss --> Update["Backward và cập nhật tham số"]
    Update --> Eval["Đánh giá checkpoint và phân tích lỗi"]
    EvalData["Prompt từ tập dev hoặc test giữ riêng"] --> Eval
```

### Conditional và các vị trí hợp lệ

Với prompt $x$ và câu trả lời $y$, PADRE ước lượng full conditional $p_\theta(y_i \mid x,y_{-i})$ bằng softmax tại vị trí bị mask $i$. Chain rule vẫn đúng cho phân phối chung của câu trả lời. Thiết kế này dùng các full conditionals do denoiser ước lượng để xây điểm huấn luyện. [PADRE, §4.2–4.4][padre]

- Ghép prompt và completion theo đúng vị trí token của model, sau đó padding theo batch. Chỉ lấy vị trí trong phần nội dung completion. Prompt, padding và token đặc biệt như EOS nằm ngoài tập vị trí được chấm trong cấu hình MVP.
- Với một completion có $L$ token hợp lệ, lấy mẫu đều $m = \min(K,L)$ vị trí khác nhau. Mỗi vị trí tạo **một input riêng**. Conditional batch giữ chỉ số completion, vị trí tuyệt đối, target ID và attention mask để ánh xạ logits về đúng token. Có thể chia các input riêng này thành microbatch để giới hạn VRAM.
- Tính trung bình loss trên các vị trí mẫu hợp lệ **trong từng completion**, rồi lấy trung bình giữa các completion hợp lệ. Cách này ước lượng trung bình theo token của mỗi completion và cho mỗi completion trọng số bằng nhau. Kiểm tra `valid_pos_mask` trước khi tính mẫu số. Bỏ completion rỗng khỏi loss và ghi số lượng bị bỏ. Nếu nhóm chọn mục tiêu là tổng theo token, cần nhân trung bình mẫu với $L$.

### Reward và bước cập nhật

1. Sinh ít nhất hai completion cho mỗi prompt trong PoC kiểm tra reward. Tính reward dựa trên đáp án cuối đã chuẩn hóa. Parser của prediction chỉ đọc completion, parser của gold đọc dữ liệu tham chiếu. Khởi đầu với reward correctness, rồi cân nhắc thêm format reward sau khi có kiểm thử parser và kiểm tra mẫu sinh.
2. Chuẩn hóa reward theo từng nhóm completion. Nhóm có reward đồng nhất nhận advantage bằng 0. Log số nhóm có reward phân biệt để biết batch có tín hiệu học hay không.
3. Lưu `old_logp` ở policy đã sinh rollout, trên cùng các ngữ cảnh đã mask và cùng cách chấm với `policy_logp`. Giữ cố định rollout, vị trí, target và `old_logp` trong các lần cập nhật trên batch đó, nếu có. Gradient đi qua điểm của policy hiện tại. Reward, advantage và điểm snapshot được giữ cố định.
4. Tính tỷ lệ $\rho_i=\exp(\ell_{\theta,i}-\ell_{\mathrm{old},i})$. Với advantage $A$ của completion, loss tại vị trí $i$ là $-\min(\rho_i A,\operatorname{clip}(\rho_i,1-\epsilon,1+\epsilon)A)$. Ở bước đầu trên rollout mới, $\rho_i=1$ nếu điểm hiện tại và điểm snapshot trùng nhau. Bước này kiểm tra gradient và cập nhật tham số. Muốn đánh giá tác dụng của clipping, cần kiểm tra riêng trường hợp ratio thay đổi, chẳng hạn khi tái sử dụng rollout.

**Quan hệ với PADRE.** Eq. (14) của PADRE đặt $\pi_{\mathrm{ref}}$ ở mẫu số. Task B đề xuất một biến thể MVP dùng snapshot $\pi_{\mathrm{old}}$ làm mẫu số. Nếu dùng thêm regularization, $\pi_{\mathrm{ref}}$ là checkpoint tham chiếu được đóng băng riêng. Tính categorical KL bằng tổng trên vocabulary từ hai phân phối logits ở cùng ngữ cảnh đã mask. Trung bình log-ratio của target token chỉ dùng để theo dõi, vì gradient trực tiếp qua đại lượng đó bỏ phần phụ thuộc của phân phối lấy mẫu vào policy. PoC kiểm tra gradient từ reward đặt hệ số KL bằng 0. [PADRE, Eq. (14) và Appendix §8.1][padre]

## 4. Thiết kế thực nghiệm

| Lượt đánh giá hoặc thử nghiệm | Thiết lập | Dùng để trả lời |
| --- | --- | --- |
| **Base** | LLaDA-8B-Instruct ban đầu, đánh giá trên cùng tập giữ riêng và cùng cấu hình sinh với hai checkpoint hậu huấn luyện. | Mốc trước huấn luyện cho RQ1. |
| **Adapted Diffu-GRPO** | Đối chứng dùng chung checkpoint khởi tạo, dữ liệu, reward đúng–sai, vòng lặp RL và thiết lập sinh với Sampled PKL. | Đối chứng cho RQ2 và RQ3. |
| **Sampled PKL** | Huấn luyện với đầu vào che riêng từng vị trí đã lấy mẫu. | Phương pháp chính cho RQ1, RQ2 và RQ3. |
| **Thử nghiệm bổ sung** | Nếu Sampled PKL vượt tài nguyên, thử PKL-U trên cấu hình tương đương để đo mức tiết kiệm bộ nhớ hoặc thời gian. Có thể thử thêm các giá trị $K$ khi ngân sách cho phép. | Đo ảnh hưởng của estimator hoặc số vị trí lên chất lượng và chi phí. |

- **Dữ liệu và độ đo.** Dùng các ID dev tách từ train GSM8K để kiểm tra pipeline và chọn cấu hình. Giữ test cho đánh giá cuối. Numeric Exact Match tính trên toàn bộ ID đã chọn để đánh giá, gồm cả completion trống hoặc parse lỗi. Báo cáo thêm parse rate.
- **So sánh công bằng.** Giữ chung prompt template, số bước denoising, giới hạn độ dài, nhiệt độ, parser và tập đánh giá giữa các checkpoint. Khi so estimator, giữ chung cấu hình huấn luyện ngoài estimator nếu khả thi. Báo cáo chất lượng ở cùng số update hoặc cùng ngân sách thời gian tùy mục tiêu, kèm VRAM đỉnh và khối lượng mỗi run. Với pilot một seed, báo rõ kết quả của một lần chạy.
- **Phân tích định tính.** Xem các mẫu trước và sau hậu huấn luyện, gồm đáp án được sửa, lỗi mới và lỗi lặp lại. Phân biệt lỗi lập luận hoặc tính toán, đáp án bị cắt và lỗi parser. So sánh Base với Sampled PKL cho biết thay đổi sau hậu huấn luyện. So sánh với Adapted Diffu-GRPO trên thiết lập chung là căn cứ để đánh giá đóng góp của estimator.

## 5. Bằng chứng GĐ1 và PoC tích hợp

| Thành viên | Kết quả đã ghi nhận | Hệ quả cho thiết kế |
| --- | --- | --- |
| **Phong** | Báo cáo 19 kiểm thử đạt trên CPU, gồm đối chiếu gradient, lấy mẫu vị trí, kiểm tra mask và cập nhật AdamW trên mô hình masked diffusion nhỏ hai tầng. Phép ghép nhiều vị trí mask khớp cách mask từng vị trí ở một tầng nhưng lệch ở hai tầng. [Bằng chứng PoC PADRE][phong-evidence] | Ưu tiên mask tường minh từng token làm mốc kiểm tra. Các kết quả CPU xác nhận công thức và hành vi trên mô hình nhỏ. |
| **Kiệt** | Khảo sát đề xuất d1/diffu-GRPO làm baseline hậu huấn luyện và numeric exact match sau trích xuất đáp án làm độ đo chính. Evaluator có 6 unit test đạt và được thử trên 3 mẫu tổng hợp có đáp án biết trước. [Related Work][kiet-review] · [Kiểm thử evaluator][kiet-evidence] | Dùng chung quy tắc chuẩn hóa đáp án cho đối chứng và phương án PKL. Ghi thêm tỷ lệ parse thành công để thấy lỗi định dạng. Mẫu tổng hợp chỉ kiểm tra evaluator. |
| **Thi** | E4 ghi nhận bước cập nhật LoRA thật với trainer **diffu-GRPO** trên một T4, rank 32 và sinh từng lời giải. Cấu hình $G=4$, độ dài sinh 128 đạt VRAM đỉnh 12,9 GiB. Cấu hình $G=2$, độ dài sinh 256 chạy được. $G=6$ ở độ dài sinh 128 bị OOM khi forward có gradient. [Báo cáo khả thi, mục 4b và 5][thi-evidence] | Dùng các cấu hình đã chạy của E4 làm mốc chọn ngân sách cho PoC PKL. Báo cáo đo pha sinh chiếm 90–95% thời gian mỗi bước ở các cấu hình thử, nên cần ghi riêng thời gian rollout và tính conditional. |

### E5 — Đang chờ kiểm chứng

E5 là PoC tích hợp cho GĐ2. Kết quả E4 của Thi xác nhận bước cập nhật diffu-GRPO trên T4. E5 sẽ kiểm tra riêng bước cập nhật **Sampled PKL trên LLaDA-8B-Instruct**. [Báo cáo khả thi của Thi][thi-evidence] · [Cấu hình và điều kiện đạt E5](06_MASTER_DESIGN.md#5-kiểm-tra-reward-và-e5)

E5 sẽ dùng cùng checkpoint và thiết lập sinh được ghi rõ, chạy từ rollout qua parser và reward đến conditional mask, loss, backward và optimizer step. Chọn một nhóm mẫu có reward khác nhau để kiểm tra tín hiệu học. Ghi gradient, mức thay đổi tham số, VRAM đỉnh và thời gian từng phần. Nếu thử PKL-U, so trên cấu hình tương đương để đo lợi ích về chi phí.

| Kiểm tra | Điều kiện đạt |
| --- | --- |
| **Conditional** | Trên ví dụ có logits biết trước, log-prob khớp log-softmax ở target. Thay target nhưng vẫn che đúng vị trí cho cùng input và cùng logits trong điều kiện xác định. Thêm padding giữ nguyên điểm và loss trên các vị trí hợp lệ trong sai số cho phép. |
| **Parser và reward** | Chấm đúng số âm, dấu phân cách, phân số hoặc số thập phân tương đương theo quy tắc đã chọn. Câu trả lời rỗng, xung đột hoặc không hợp lệ được xử lý nhất quán. Gold và số xuất hiện trong prompt nằm ngoài phần text dùng để trích đáp án dự đoán. |
| **Gradient từ reward** | Dùng một nhóm có reward khác nhau với hệ số KL và weight decay bằng 0. Policy loss hữu hạn, gradient trước clipping khác 0 và hữu hạn, ít nhất một tham số trainable đổi sau optimizer step. Có thể dùng nhóm kiểm soát ở unit test, rồi kiểm tra riêng bằng model ứng viên với completion do model sinh. |
| **Tài nguyên thực tế** | Chạy toàn bộ từ rollout tới optimizer step trên cấu hình dự kiến. Ghi checkpoint và revision, dtype, thiết bị, $B$, $G$, $K$, độ dài chuỗi, số bước denoising, peak VRAM và thời gian các bước chính. Lưu số đo thực tế và lỗi nếu có. |

Master Design đã chốt checkpoint khởi tạo, dataset và đối chứng. Dựa trên số đo E5 và giờ GPU thực tế, nhóm sẽ chọn quy mô huấn luyện và đánh giá. Nếu Sampled PKL vượt tài nguyên, có thể giảm $K$ hoặc chia nhỏ lượt tính log-prob trước khi đánh giá PKL-U. Log, generations và kết quả đo lưu ở Drive nhóm. GitHub lưu mã kiểm chứng, cấu hình và hướng dẫn chạy lại.

## Tài liệu tham khảo

- Shankar, S. (2026). [Pseudo-Likelihood Training for Reasoning Diffusion Language Models][padre]. EACL 2026.
- Zhao, S. và cộng sự (2025). [d1: Scaling Reasoning in Diffusion Large Language Models via Reinforcement Learning](https://arxiv.org/abs/2504.12216) và [mã nguồn d1][d1].
- Zhu, F. và cộng sự (2026). [LLaDA 1.5: Variance-Reduced Preference Optimization for Large Language Diffusion Models](https://aclanthology.org/2026.acl-long.524/).
- [GSAI-ML/LLaDA-8B-Instruct][llada] và [GSM8K][gsm8k].
- `LM-code_requirements.pdf`, mục I.2–I.5 và III.2.4–III.2.6, yêu cầu về dữ liệu, phương pháp, thực nghiệm và phân tích.

[padre]: https://aclanthology.org/2026.eacl-long.257/
[d1]: https://github.com/dllm-reasoning/d1
[llada]: https://huggingface.co/GSAI-ML/LLaDA-8B-Instruct
[gsm8k]: https://huggingface.co/datasets/openai/gsm8k
[phong-evidence]: https://github.com/HoaiPhuoc-03/LM49-Diffusion-Reasoning/blob/a1385aad25a9977819db925b4ce3e81fcebd968f/poc/PADRE_POC_EVIDENCE.md
[kiet-review]: 02B_RELATED_WORK.md
[kiet-evidence]: https://github.com/HoaiPhuoc-03/LM49-Diffusion-Reasoning/blob/b5c665c79bf4a6a7ea15e869f1680bcaed7ff78c/poc/RELATED_WORK_EVAL_SMOKE.md
[thi-evidence]: 05_FEASIBILITY_REPORT.md
