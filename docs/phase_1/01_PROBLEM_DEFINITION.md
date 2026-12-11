# Task A – Problem Definition (LM49)

## 1. Phát biểu bài toán

**LM49 nghiên cứu cách dùng pseudo-likelihood trong hậu huấn luyện mô hình ngôn ngữ khuếch tán để cải thiện khả năng suy luận.** Cho một mô hình đã được huấn luyện trước và dữ liệu bài toán suy luận, nhóm cần thiết kế một phương pháp hậu huấn luyện dựa trên pseudo-likelihood, rồi kiểm chứng chất lượng câu trả lời và chi phí tính toán.

Với masked diffusion, mô hình sinh câu trả lời qua nhiều bước khử nhiễu. Quy tắc chuỗi vẫn đúng với phân phối chung của câu trả lời. Khó khăn nằm ở việc tính xác suất của cả chuỗi từ quá trình sinh. Với cơ chế khử nhiễu ngẫu nhiên, phép tính này có thể phải lấy tổng xác suất qua nhiều đường khử nhiễu.

Pseudo-likelihood xây dựng điểm số từ xác suất có điều kiện của từng token. Với đề bài $x$ và câu trả lời $y$, mỗi thừa số $p_\theta(y_i \mid x, y_{-i})$ chấm token $y_i$ dựa trên đề bài và toàn bộ token còn lại trong câu trả lời. Tích các thừa số này là pseudo-likelihood, một điểm số phản ánh mức độ phù hợp của các token với ngữ cảnh đầy đủ. PADRE dùng các xác suất có điều kiện để xây dựng mục tiêu hậu huấn luyện và là phương pháp tham khảo của đồ án. [Shankar, EACL 2026, §4][padre]

## 2. Mục tiêu và câu hỏi nghiên cứu

Mục tiêu là đánh giá phương pháp theo hai mặt. **Chất lượng suy luận** được đo bằng độ đo phù hợp với bài toán và bằng phân tích các ví dụ mô hình làm đúng hoặc sai. **Chi phí tính toán** được đo trong lúc huấn luyện, dựa trên nguồn lực thực tế của nhóm.

| Câu hỏi nghiên cứu | Cách kiểm chứng dự kiến |
| --- | --- |
| **RQ1.** Chất lượng suy luận thay đổi thế nào sau khi hậu huấn luyện bằng pseudo-likelihood? | So sánh mô hình ban đầu và mô hình sau hậu huấn luyện trên cùng tập kiểm thử, với cùng thiết lập sinh câu trả lời và cách chấm. |
| **RQ2.** Phương pháp dựa trên pseudo-likelihood đạt kết quả thế nào so với một baseline khả thi? | Chọn baseline sau khảo sát. Khi khả thi, giữ cùng checkpoint ban đầu, dữ liệu, cách đánh giá và ngân sách huấn luyện để làm rõ ảnh hưởng của phương pháp. |
| **RQ3.** Mức thay đổi về chất lượng đi kèm chi phí huấn luyện ra sao? | Ghi phần cứng và ít nhất một chỉ số chi phí như thời gian chạy hoặc VRAM đỉnh. Khi so sánh chi phí, dùng cùng phần cứng và ghi lượng công việc của từng lần chạy, chẳng hạn số bước cập nhật hoặc số câu trả lời được sinh. |

Dùng các ví dụ trước và sau hậu huấn luyện để phân tích những lỗi được sửa, lỗi còn lại và lỗi mới phát sinh. Nếu thiết kế được chọn có nhiều cách ước lượng pseudo-likelihood khả thi, nhóm có thể so sánh thêm tác động của chúng lên chất lượng và chi phí.

## 3. Đầu vào, đầu ra và ví dụ

| Bước | Đầu vào | Đầu ra |
| --- | --- | --- |
| **Hậu huấn luyện** | Mô hình khuếch tán ban đầu, tập bài toán suy luận và thông tin tham chiếu nếu phương pháp cần | Checkpoint sau hậu huấn luyện |
| **Suy luận** | Một đề bài từ tập kiểm thử giữ riêng | Câu trả lời sinh ra. Các bước giải được đưa vào đầu ra khi tác vụ yêu cầu. |
| **Đánh giá** | Câu trả lời sinh ra, dữ liệu tham chiếu và số liệu đo chi phí huấn luyện | Điểm theo độ đo của bài toán, các ví dụ để phân tích lỗi và số liệu chi phí |

**Ví dụ.** Đầu vào là “Lan có 5 quyển sách. Minh có nhiều hơn Lan 3 quyển. Hỏi Minh có bao nhiêu quyển sách?” Một đầu ra mong đợi là “Minh có 5 + 3 = 8 quyển sách.” Nếu đánh giá theo đáp án cuối, giá trị tham chiếu là **8**.

Để minh họa cách chấm pseudo-likelihood, giả sử biểu diễn câu trả lời bằng ba token trừu tượng. Khi che token thứ hai, mô hình dùng đề bài và hai token còn lại để ước lượng xác suất của token bị che. Với ba xác suất giả định lần lượt là 0,80, 0,50 và 0,75, pseudo-likelihood bằng $0.80 \times 0.50 \times 0.75 = 0.30$. Các giá trị này chỉ dùng để minh họa phép tính.

```mermaid
flowchart LR
    Base["Mô hình khuếch tán ban đầu"] --> Train["Hậu huấn luyện dựa trên pseudo-likelihood"]
    Data["Dữ liệu suy luận dùng để huấn luyện"] --> Train
    Reward["Reward hoặc verifier trong phương án RL kiểu PADRE"] -.-> Train
    Train --> Model["Mô hình sau hậu huấn luyện"]
    Train --> Cost["Đo chi phí huấn luyện"]
    Model --> Generate["Sinh câu trả lời"]
    Test["Đề bài từ tập kiểm thử giữ riêng"] --> Generate
    Generate --> Eval["Chấm chất lượng và phân tích lỗi"]
```

## 4. Phạm vi và ràng buộc

- **Trong phạm vi** · Hậu huấn luyện một mô hình ngôn ngữ khuếch tán đã có, tập trung vào masked diffusion. Thực nghiệm có đối chứng để đo chất lượng suy luận, ghi chi phí và phân tích lỗi.
- **Ngoài phạm vi** · Huấn luyện mô hình từ đầu, chứng minh lại lý thuyết PADRE và tái hiện toàn bộ thiết lập thực nghiệm của bài báo.
- **Nguồn lực** · Chọn quy mô mô hình, dữ liệu và ngân sách chạy dựa trên GPU, VRAM, thời gian và bằng chứng từ PoC.
- **Độ tin cậy** · Giữ riêng tập kiểm thử và dùng nhất quán cách sinh, trích xuất, chấm đáp án giữa các phương pháp được so sánh.

## 5. Yêu cầu môn học và lựa chọn của nhóm

- **Bắt buộc** · Mô tả bài toán, mục tiêu, phạm vi, đầu vào và đầu ra, kèm ví dụ và sơ đồ. Trong đồ án cuối kỳ, mô tả dữ liệu và phương pháp, đánh giá bằng độ đo tự động phù hợp, rồi phân tích kết quả cả định lượng lẫn định tính. (`LM-code_requirements.pdf`, mục I.1–I.5.)
- **Khuyến khích** · Có ít nhất một baseline phù hợp. Môn học khuyến khích và có điểm cộng khi dùng dữ liệu tiếng Việt, dữ liệu liên quan đến Việt Nam hoặc tái sử dụng, mở rộng dữ liệu đồ án giữa kỳ. (`LM-code_requirements.pdf`, mục I.2–I.3.)
- **Nhóm quyết định** · Dùng PADRE làm tài liệu tham khảo chính. Chốt checkpoint, dataset, baseline, cách ước lượng pseudo-likelihood, độ đo và ngân sách huấn luyện sau khảo sát và PoC. (`LM-code_requirements.pdf`, mục I.7.)

## Tài liệu tham khảo

- Shankar, S. (2026). [Pseudo-Likelihood Training for Reasoning Diffusion Language Models][padre]. EACL 2026, tr. 5514–5529.
- Besag, J. (1975). [Statistical Analysis of Non-Lattice Data](https://doi.org/10.2307/2987782). *The Statistician*, 24(3), 179–195.
- `LM-code_requirements.pdf`, mục I.1–I.5, I.7 và III.2.6, yêu cầu chung cho đề tài mã LM.

[padre]: https://aclanthology.org/2026.eacl-long.257/
