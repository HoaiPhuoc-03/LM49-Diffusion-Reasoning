# Phân tích chuyên sâu bài báo PADRE (EACL 2026)

**Người thực hiện:** Phong  
**Giai đoạn:** GĐ1 – Nghiên cứu và Thiết kế (Đề tài LM49)  
**Branch:** `phong/research/padre-review`  
**Nguồn chính:** Shiv Shankar (2026), *PADRE: Pseudo-Likelihood Training for Reasoning Diffusion Language Models*, Proceedings of the 19th Conference of the European Chapter of the Association for Computational Linguistics (EACL 2026), Volume 1: Long Papers, trang 5514–5529  
**Tài liệu kiểm chứng PoC kèm theo:** [padre_poc.py](../../poc/scripts/padre_poc.py), [test_padre_poc.py](../../poc/scripts/test_padre_poc.py), [PADRE_POC_EVIDENCE.md](../../poc/PADRE_POC_EVIDENCE.md).

> [!NOTE]
> **Nguyên tắc giới hạn tri thức:** Toàn bộ cơ sở lý thuyết, công thức, mô hình, tập dữ liệu, baseline, siêu tham số, phần cứng, kết quả, hạn chế và trích dẫn trong tài liệu này chỉ sử dụng thông tin được trình bày trực tiếp trong bài báo PADRE (Shankar, 2026) và các công trình được bài báo trích dẫn (trang 5522–5524). Các chi tiết bài báo không công bố trực tiếp (ví dụ: giá trị cụ thể của $G$, $\beta$, $\epsilon$, batch size, kích thước block $K$, việc dùng full fine-tuning hay LoRA, hoặc các ô `N/A` ở Table 1) được ghi rõ là không được nêu trong bài báo (hoặc kế thừa từ cấu hình của Zhao et al., 2025).

---

## Phần A. Kiến thức nền

### A.1. Autoregressive Language Models (AR LLMs) và Masked Diffusion Language Models (dLLMs)

#### 1. Autoregressive Language Models (AR LLMs)
Các mô hình ngôn ngữ tự hồi quy (Autoregressive Transformer LLMs) biểu diễn phân phối xác suất của một chuỗi sinh ra $y = (y^1, \dots, y^L)$ cho trước prompt $x$ bằng cách phân rã tuần tự từ trái sang phải theo quy tắc chuỗi (Sec. 4, trang 5517):

$$\log \pi_\theta(y \mid x) = \sum_{l=1}^{L} \log \pi_\theta(y^l \mid y^{<l}, x)$$

Nhờ cấu trúc phân rã nhân quả (causal factorization) này, mô hình AR vừa sinh token tuần tự vừa tính được **chính xác** log-likelihood ở mức từng token $\log \pi_\theta(y^l \mid y^{<l}, x)$ và toàn bộ chuỗi $\log \pi_\theta(y \mid x)$ một cách hiệu quả chỉ trong một lượt truyền thẳng (Sec. 1, Sec. 2, Sec. 4). Tuy nhiên, quá trình sinh tuần tự vốn có của AR tạo ra ràng buộc về tính tuần tự khi sinh các chuỗi dài (Sec. 1, trang 5514).

#### 2. Masked Diffusion Language Models (dLLMs)
Các mô hình ngôn ngữ khuếch tán (dLLMs, còn gọi là Masked Diffusion Language Models) là một lớp mô hình khuếch tán rời rạc (discrete diffusion models) sinh văn bản bằng quá trình khử nhiễu lặp (iterative denoising) từ trạng thái bị che hoàn toàn bởi token đặc biệt `[MASK]` (Sec. 1, Sec. 2.1, Sec. 9.1; Austin et al., 2021a; Sahoo et al., 2024; Shi et al., 2024; Nie et al., 2025). Khác với AR sinh tuần tự từng token và khác với BERT chỉ điền khuyết một bước (single-step infilling), dLLM tinh chỉnh dự đoán qua nhiều bước để phá vỡ tính tuần tự của mô hình AR và cho phép sinh chuỗi linh hoạt, mạch lạc toàn cục hơn (Sec. 1, Sec. 9.1).

Theo mô tả trong Sec. 2.1 và Sec. 9.1 (dựa trên Zhao et al., 2025 và Nie et al., 2025):

1. **Quá trình thuận (Forward Process):** Cho chuỗi sạch $x_0$ (gồm các vector one-hot độ dài $L$) và bước thời gian $t \in [0, 1]$, trong đó $t = 0$ là chuỗi sạch và $t = 1$ là chuỗi bị che toàn bộ. Nhiễu được điều khiển bởi lịch trình $\alpha_t$ giảm nghiêm ngặt theo $t$ ($\alpha_t$ là xác suất một token được giữ nguyên). Với mỗi vị trí $i$:

$$q(x_t^i \mid x_0^i) = \begin{cases} \alpha_t, & \text{nếu } x_t^i = x_0^i \text{ (token giữ nguyên)} \\ 1 - \alpha_t, & \text{nếu } x_t^i = \text{[MASK]} \text{ (token bị che)} \end{cases}$$

hay viết dưới dạng phân phối hạng mục (categorical distribution):

$$q(x_t \mid x_0) = \text{Cat}\big(x_t;\, \alpha_t x_0 + (1 - \alpha_t)\text{[MASK]}\big)$$

Các lịch trình phổ biến gồm tuyến tính $\alpha_t = 1 - t$ (được LLaDA của Nie et al., 2025 sử dụng) và cosine $\alpha_t = \cos\left(\frac{\pi}{2}t\right)$ (Sec. 9.1, trang 5526).

2. **Quá trình nghịch (Reverse Process):** Mạng nơ-ron $f_\theta$ được huấn luyện để dự đoán $x_0$ từ $x_t$ (tương tự BERT nhưng có điều kiện theo mức che $t$). Với hai bước $s < t$, phân phối chuyển tiếp nghịch $q(x_s^i \mid x_t^i)$ suy ra từ định lý Bayes gồm 3 trường hợp (Sec. 9.1, trang 5527):
   - Nếu $x_t^i \neq \text{[MASK]}$: $q(x_s^i \mid x_t^i) = \delta(x_s^i = x_t^i)$ (token đã mở khóa giữ nguyên).
   - Nếu $x_t^i = \text{[MASK]}$ và $x_s^i = \text{[MASK]}$: $q(x_s^i \mid x_t^i) = \frac{1 - \alpha_s}{1 - \alpha_t}$ (tiếp tục giữ nguyên trạng thái che).
   - Nếu $x_t^i = \text{[MASK]}$ và $x_s^i \neq \text{[MASK]}$: $q(x_s^i \mid x_t^i) = \frac{\alpha_s - \alpha_t}{1 - \alpha_t}\pi_\theta(x_0^i \mid x_t)$ (mở khóa token theo dự đoán của mô hình).

Do quá trình thuận làm nhiễu độc lập từng token, nhân chuyển tiếp nghịch (reverse process kernel) phân rã được trên tập các vị trí đang bị che $M_t$ (Eq. 15 & Eq. 21, trang 5519 & 5525):

$$\pi_\theta(y_{t-1} \mid y_t) = \prod_{k \in M_t} f_\theta(y_k \mid y_t) \prod_{k \notin M_t} \delta(y_t^k)$$

3. **Hàm mục tiêu tiền huấn luyện (ELBO):** Vì $\pi_\theta(x_0)$ không tính trực tiếp được (intractable), dLLM tối ưu cận dưới chứng cứ (Evidence Lower Bound – ELBO). Khi chia $[0, 1]$ thành $T$ khoảng rời rạc, hàm mất mát ELBO có dạng (Sec. 2.1 & Sec. 9.1, trang 5516 & 5527):

$$\mathbb{E}_{t, x_0, x_t} \left[ \frac{\partial_t \alpha_t}{1 - \alpha_t} \sum_{i=1}^{L} \mathbb{I}[x_t^i = \text{[MASK]}] \cdot \log \pi_\theta(x_0^i \mid x_t) \right]$$

---

### A.2. Likelihood và Pseudo-Likelihood

- **Likelihood (Hàm hợp lý đồng thời):** Với một chuỗi $y = (y^1, \dots, y^L)$ sinh ra từ mô hình $\pi_\theta$ theo prompt $x$, likelihood toàn chuỗi là $\pi_\theta(y \mid x)$. Trong AR LLM, likelihood tách thành tích các xác suất điều kiện nhân quả $\prod_{l=1}^L \pi_\theta(y^l \mid y^{<l}, x)$. Trong dLLM, mô hình không tham số hóa trực tiếp $\pi_\theta(y \mid x)$ mà chỉ tham số hóa các phân phối điều kiện khử nhiễu cục bộ (Sec. 4.2, trang 5517).
- **Pseudo-likelihood (hàm giả hợp lý, Besag 1975, 2001).** Với đề bài $x$ và lời giải $y$, chấm từng token dựa trên đề bài và toàn bộ các token còn lại, rồi nhân các xác suất có điều kiện đó. [PADRE Eq. 12, trang 5518](https://aclanthology.org/2026.eacl-long.257.pdf#page=5)

$$\text{PL}_\theta(y \mid x) = \prod_{i=1}^{L} \pi_\theta(y^i \mid x,y^{-i})$$

Ở đây $y^{-i}$ là các token còn lại sau khi bỏ token thứ $i$. Tích trên là điểm số cho lời giải và nói chung khác xác suất sinh cả chuỗi $\pi_\theta(y\mid x)$. Kết quả lý thuyết áp dụng cho toàn bộ các phân phối điều kiện. Với hai phân phối có xác suất dương trên toàn miền, nếu chúng khớp điều kiện ở mọi vị trí và mọi ngữ cảnh thì chúng khớp cả phân phối chung. [PADRE Theorem 1, trang 5517](https://aclanthology.org/2026.eacl-long.257.pdf#page=4)

---

### A.3. RL, KL-Regularized RL, PPO và GRPO

1. **Reinforcement Learning (RL) và Policy Gradient (PGRL):** Trong giai đoạn hậu huấn luyện (post-training) nhằm nâng cao khả năng suy luận của LLM, RL cho điểm thưởng dương $r(x, y)$ khi mô hình sinh câu trả lời đúng và phạt câu trả lời sai (Sec. 1, Sec. 3; Ouyang et al., 2022; Luong et al., 2024). Các thuật toán Policy Gradient (Sutton và Barto, 1998; Sutton et al., 1999; Williams, 1992; Williams và Peng, 1990) tối ưu kỳ vọng phần thưởng $\mathbb{E}_{y \sim \pi_\theta}[r(x, y)]$, sử dụng đồng nhất thức hàm điểm (score-function identity): $\nabla_\theta \mathbb{E}_{p_\theta}[f] = \mathbb{E}_{p_\theta}[\nabla_\theta \log p_\theta \cdot f + \nabla_\theta f]$, đòi hỏi phải tính được $\log \pi_\theta(y \mid x)$ hoặc xác suất ở mức token.

2. **KL-Regularized RL:** Việc tối đa hóa thuần túy $\mathbb{E}_{\tau \sim \pi}[r(\tau)]$ thường khiến LLM sụp đổ phân phối (distribution collapse) vào một vài đầu ra có phần thưởng cao nhưng thiếu đa dạng (Choshen et al., 2019; Paulus et al., 2017; Sec. 11, trang 5529). Vì vậy, chuẩn mực trong RLHF và suy luận là tối ưu lợi tức có chuẩn hóa KL tới chính sách tham chiếu $\pi_{\text{ref}}$ (Eq. 34, trang 5529; Ziebart et al., 2008, 2010; Neu et al., 2017; Ouyang et al., 2022):

$$J_\beta(\pi) = \mathbb{E}_{\tau \sim \pi}[r(\tau)] - \beta D_{\text{KL}}(\pi \parallel \pi_{\text{ref}}), \quad \beta > 0$$

3. **Proximal Policy Optimization (PPO – Schulman et al., 2017b):** Khắc phục nhược điểm bước cập nhật quá lớn gây mất ổn định của REINFORCE thuần túy và đơn giản hóa TRPO (Schulman et al., 2017a), PPO dùng hàm thay thế bị cắt ngưỡng (clipped surrogate objective) trên các quỹ đạo $y \in D_k$ thu từ chính sách cũ $\pi_{\theta_k}$ (Sec. 2, trang 5515):

$$J(\pi) = \mathbb{E}_{y \in D_k}\left[\min\left(\frac{\pi_\theta(y)}{\pi_{\theta_k}(y)} A(y),\; \text{clip}\left(\frac{\pi_\theta(y)}{\pi_{\theta_k}(y)}, \varepsilon\right) A(y)\right)\right]$$

trong đó $\text{clip}(\cdot, \varepsilon)$ giới hạn tỉ số trong $[1 - \varepsilon, 1 + \varepsilon]$. Với mô hình phân rã theo bước/token (AR hoặc MDP), hàm mục tiêu viết lại thành tổng trên các xác suất điều kiện từng token.

4. **Group Relative Policy Optimization (GRPO – Shao et al., 2024; Guo et al., 2025):** Với mỗi prompt $x$, GRPO lấy mẫu một nhóm $G$ câu trả lời $\{y^1, \dots, y^G\}$, chấm điểm bằng verifier (ví dụ cho toán học) hoặc hàm thưởng, rồi chuẩn hóa phần thưởng trong nhóm để làm advantage mức câu trả lời (Eq. 1, trang 5515):

$$\widehat{A}^i = \frac{r(x, y^i) - \text{mean}\big(r(x, y^1), \dots, r(x, y^G)\big)}{\text{stdev}\big(r(x, y^1), \dots, r(x, y^G)\big)}$$

Hàm mục tiêu của GRPO kết hợp clipping kiểu PPO với chuẩn hóa KL (Sec. 2, trang 5515):

$$J^{\text{GRPO}}(\pi) = \sum_{i=1}^{G} \frac{1}{|y_i|} \sum_{t=1}^{|y_i|} \min\left[\frac{\pi(a_t^i \mid s_t^i)}{\pi_{\theta_k}(a_t^i \mid s_t^i)} \widehat{A}^i,\; \text{clip}\left(\frac{\pi(a_t^i \mid s_t^i)}{\pi_{\theta_k}(a_t^i \mid s_t^i)}, \epsilon\right) \widehat{A}^i\right] - \beta D_{\text{KL}}(\pi \parallel \pi_{\text{ref}})$$

với $a_t^i$ là token thứ $t$ của $y^i$ và $s_t^i = (y_{<t}^i, x)$. Nhờ dùng phần thưởng chuẩn hóa theo nhóm thay cho mạng giá trị (value function / critic), GRPO giảm phương sai tương tự PPO nhưng đơn giản hơn để triển khai cho hậu huấn luyện LLM (Wang et al., 2024a).

---

### A.4. Khó khăn khi tính likelihood của dLLM và ảnh hưởng đến huấn luyện reasoning

Theo phân tích tại Sec. 1, Sec. 3 và Sec. 4.2 của PADRE, bài toán cốt lõi cản trở việc áp dụng PGRL/PPO/GRPO lên dLLM là:

1. **Khó tính xác suất đồng thời $\pi_\theta(y \mid x)$.** Quy tắc chuỗi $\pi_\theta(y \mid x)=\prod_l \pi_\theta(y^l \mid y^{<l},x)$ vẫn đúng cho dLLM. Mô hình tự hồi quy trực tiếp cho các xác suất theo tiền tố. Masked dLLM trực tiếp dự đoán token từ trạng thái bị che ở từng bước khử nhiễu. Để tính xác suất chính xác của lời giải cuối, cần lấy tổng qua các quỹ đạo khử nhiễu $y_{1:T}$ có thể sinh ra lời giải đó. [PADRE §4.2](https://aclanthology.org/2026.eacl-long.257.pdf#page=4) · [§5](https://aclanthology.org/2026.eacl-long.257.pdf#page=8)
2. **Các giải pháp thay thế hiện có đều đánh đổi giữa chi phí, phương sai và độ lệch (bias):**
   - **Ước lượng ELBO bằng Monte Carlo (Nie et al., 2025):** Tính tốn kém vì cần lấy mẫu nhiều bước thời gian/mẫu nhiễu và chịu phương sai cao. Để giảm phương sai này, **VRPO / LLaDA 1.5** (Zhu et al., 2025) đề xuất kỹ thuật antithetic sampling, nhưng vẫn dựa trên xấp xỉ ELBO bằng Monte Carlo (Sec. 3, trang 5516).
   - **Xấp xỉ mean-field một bước (d1 / diffu-GRPO – Zhao et al., 2025):** Thực hiện một bước khử nhiễu duy nhất (che toàn bộ phần trả lời hoặc che ngẫu nhiên một phần đầu ra) để xấp xỉ xác suất từng vị trí token. Tuy nhanh, thực nghiệm trong PADRE (Sec. 5 & Fig. 2, trang 5521) cho thấy phân kỳ KL giữa mô hình thật của LLaDA-8B và xấp xỉ một bước của d1 rất lớn: **2.87** trên GSM8K và **3.15** trên MATH500.
   - **Hệ quả trực tiếp lên huấn luyện reasoning bằng RL:** Khi thay thế likelihood thật vào PGRL/GRPO bằng một bộ ước lượng sai lệch, gradient thu được bị **chệch (biased gradients)**, không còn tối ưu đúng phần thưởng kỳ vọng ngay cả trong điều kiện lý tưởng (Sec. 3, trang 5516). Nghiêm trọng hơn, theo **Nota và Thomas (2019)** được trích dẫn ở Remark 1 (trang 5519), một quy tắc cập nhật dùng likelihood sai có thể **không tương thích với bất kỳ hàm mục tiêu nào** (not a gradient of any objective), dẫn tới quá trình huấn luyện suy luận mất ổn định hoặc tối ưu mù mờ. (Ngoài ra, Tang et al., 2025 với **wd1** cải tiến tỷ lệ importance sampling bằng weighted likelihood nội suy hình học giữa mô hình hiện tại và mô hình tham chiếu, Sec. 3, trang 5516–5517.)

---

## Phần B. Phân tích paper PADRE

### B.1. Động lực và ba tiêu chí cho hàm mục tiêu lý tưởng

Thay vì cố gắng xấp xỉ trực tiếp full joint likelihood $\pi_\theta(y \mid x)$ để nhét vào công thức PGRL chuẩn (vốn dễ gây lệch gradient), PADRE khai thác mối liên hệ cổ điển giữa **RL chuẩn hóa KL** và **suy diễn xác suất (probabilistic inference)** (Jaynes, 1979; Ziebart et al., 2008; Khalifa et al., 2020; Korbak et al., 2022). Theo Sec. 4.1 (trang 5517), hàm mục tiêu lý tưởng cho hậu huấn luyện dLLM phải thỏa mãn **3 tiêu chí**:

1. **(a) Hiệu quả không cần hằng số chuẩn hóa:** Tránh việc phải tính hàm phân hoạch $Z$ của phân phối đích $\tilde{q}$.
2. **(b) Không cần full joint density từ dLLM:** Có thể tính trực tiếp mà không phải đánh giá $\pi_\theta(y \mid x)$ toàn chuỗi.
3. **(c) Có bảo đảm hội tụ lý thuyết:** Điểm tối ưu toàn cục trùng khớp với điểm tối ưu của phân phối đích $q$ trong RL chuẩn hóa KL.

---

### B.2. Cơ sở toán học đầy đủ của PADRE

#### Bước 1: Quy đổi RLHF / KL-regularized RL về khớp phân phối Boltzmann (Sec. 4.1 & Sec. 8.3)
Xét phân phối đích chưa chuẩn hóa $\tilde{q}(\tau)$ và phân phối Boltzmann chuẩn hóa $q(\tau)$ (Eqs. 2–3, 26–27, trang 5517 & 5526):

$$\tilde{q}(\tau) = \pi_{\text{ref}}(\tau) \exp\big(r(\tau)/\beta\big), \qquad q(\tau) = \frac{1}{Z} \pi_{\text{ref}}(\tau) \exp\big(r(\tau)/\beta\big), \qquad Z = \sum_{\tau} \pi_{\text{ref}}(\tau)\exp\big(r(\tau)/\beta\big)$$

Khai triển hàm mục tiêu RL chuẩn hóa KL (Eqs. 28–30, trang 5526):

$$J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}[r(\tau)] - \beta \mathbb{E}_{\tau \sim \pi_\theta}\big[\log \pi_\theta(\tau) - \log \pi_{\text{ref}}(\tau)\big] = -\beta \big(D_{\text{KL}}(\pi_\theta \parallel q) - \log Z\big)$$

*(Lưu ý kỹ thuật: Phương trình (30) trong bản in của bài báo viết nhầm dấu là $-\beta(D_{\text{KL}}(\pi_\theta \parallel q) + \log Z)$; khi khai triển từ (29) với $\log q = \log \pi_{\text{ref}} + r/\beta - \log Z$, dấu đúng trước $\log Z$ bên trong ngoặc là dấu trừ $-\log Z$. Vì $\beta \log Z$ là hằng số độc lập với $\theta$, kết luận cốt lõi không đổi: tối đa hóa $J(\theta)$ tương đương với tối thiểu hóa $D_{\text{KL}}(\pi_\theta \parallel q)$.)*

#### Bước 2: Từ phân phối đồng thời sang phân phối điều kiện đơn token — Theorem 1 (Sec. 4.2)
Do khó tính trực tiếp $D_{\text{KL}}(\pi_\theta(y \mid x) \parallel q(y \mid x))$ với dLLM, PADRE dùng kết quả về các phân phối điều kiện được nêu trong Theorem 1. **Full support** là giả định rằng mỗi phân phối gán xác suất dương cho mọi chuỗi trong miền đang xét. Đổi nhiệt độ có thể thay đổi trọng số giữa các token còn được phép lấy mẫu. Token đã bị cắt bằng top-k hoặc mask cứng vẫn có xác suất bằng 0. [PADRE Theorem 1, trang 5517](https://aclanthology.org/2026.eacl-long.257.pdf#page=4)

- **Theorem 1 (Conditional equality implies joint equality, trang 5517):** Cho $p$ và $q$ là hai phân phối dương chặt trên $y = (y^1, \dots, y^L)$, và $y^{-i}$ là chuỗi $y$ bỏ đi token thứ $i$. Nếu $p(y^i \mid y^{-i}) = q(y^i \mid y^{-i})$ với mọi $i$ và mọi $y^{-i}$, thì $p(y) = q(y)$ với mọi $y$.

#### Bước 3: Từ tổng KL điều kiện bất khả thi (Eq. 4) sang hàm mục tiêu khả tính $J_{\text{PKL}}$ (Eqs. 5–10)
Từ Theorem 1, hàm mục tiêu tự nhiên là tổng phân kỳ KL trên tất cả vị trí $i$ và ngữ cảnh $y^{-i}$ (Eq. 4, trang 5518, ẩn $x$ để gọn ký hiệu):

$$\sum_{i=1}^{L} \sum_{y^{-i}} \text{KL}\big(\pi_\theta(y^i \mid y^{-i}) \parallel \tilde{q}(y^i \mid y^{-i})\big)$$

Tuy nhiên, không gian ngữ cảnh $y^{-i}$ có kích thước tổ hợp $|\mathcal{V}|^{L-1}$ nên không thể liệt kê hết. PADRE giải quyết bằng cách **đánh trọng số mỗi số hạng theo xác suất ngữ cảnh $\pi_\theta(y^{-i})$** rồi áp dụng luật kỳ vọng toàn phần $\pi_\theta(y^{-i})\pi_\theta(y^i \mid y^{-i}) = \pi_\theta(y)$ (Eqs. 5–9, trang 5518):

$$J = \sum_{i=1}^{L}\sum_{y^{-i}} \pi_\theta(y^{-i}) \text{KL}\big(\pi_\theta(y^i \mid y^{-i}) \parallel \tilde{q}(y^i \mid y^{-i})\big) = \sum_{i=1}^{L} \mathbb{E}_{y \sim \pi_\theta}\left[\log \frac{\pi_\theta(y^i \mid y^{-i})}{\tilde{q}(y^i \mid y^{-i})}\right]$$

Với mỗi vị trí $i$, KL đã lấy kỳ vọng theo token $y^i$. Vì vậy tổng bên ngoài ở vế đầu chạy qua từng ngữ cảnh $y^{-i}$ đúng một lần. Bản in Eq. 5 ký hiệu tổng theo $y$. Viết rõ miền tổng là $y^{-i}$ giúp vế đầu khớp với phép chuyển sang kỳ vọng theo chuỗi đầy đủ ở vế sau. [PADRE Eq. 5–10, trang 5518](https://aclanthology.org/2026.eacl-long.257.pdf#page=5)

Từ đó thu được hàm mục tiêu cuối cùng $J_{\text{PKL}}(\theta)$ (Eq. 10, trang 5518):

$$J_{\text{PKL}}(\theta) = \mathbb{E}_{y \sim \pi_\theta}\sum_{i=1}^{L}\big[\log \pi_\theta(y^i \mid y^{-i}) - \log \tilde{q}(y^i \mid y^{-i})\big]$$

Hàm $J_{\text{PKL}}(\theta)$ mang lại hai lợi thế quyết định:
1. **Học trực tuyến (online learning):** Không cần liệt kê không gian $y^{-i}$ hay lấy mẫu riêng lẻ từ từng phân phối điều kiện $\pi_\theta(\cdot \mid y^{-i})$; chỉ cần lấy mẫu toàn chuỗi $y \sim \pi_\theta$.
2. **Bảo toàn nghiệm tối ưu toàn cục:** Vì mỗi $\text{KL}(\cdot \parallel \cdot) \ge 0$ và trọng số $\pi_\theta(y^{-i}) > 0$ (giả sử full support), tổng có trọng số bằng $0$ khi và chỉ khi mọi KL điều kiện thành phần bằng $0$, tức $\pi_\theta = q$.

#### Bước 4: Cấu trúc exponential tilting của $\tilde{q}(y^i \mid y^{-i})$ và triệt tiêu $Z(y^{-i})$ (Eq. 11)
Phân phối điều kiện biên của mục tiêu kế thừa chính xác dạng exponential tilting từ $\pi_{\text{ref}}$ (Eq. 11, trang 5518):

$$\tilde{q}(y^i \mid y^{-i}) \propto \pi_{\text{ref}}(y^i \mid y^{-i})\exp\big(r(y^i, y^{-i})\big)$$

*(Khi viết tường minh hệ số nhiệt $\beta$, số mũ là $r(y^i, y^{-i})/\beta$.)* Lấy logarit thu được:

$$\log \tilde{q}(y^i \mid y^{-i}) = \log \pi_{\text{ref}}(y^i \mid y^{-i}) + r(y^i, y^{-i}) - \log Z(y^{-i})$$

Do $\log Z(y^{-i})$ độc lập với tham số $\theta$ của $\pi_\theta$, số hạng này là hằng số cộng thêm khi tính kỳ vọng theo $\pi_\theta(\cdot \mid y^{-i})$ và có thể **bỏ qua hoàn toàn** khi lấy đạo hàm tối ưu hóa.

#### Bước 5: Liên hệ với Pseudo-Likelihood và dẫn xuất Policy Gradient (Eqs. 12–14, 17–20 & Remark 1)
- Trong Eq. 10, số hạng đầu $\mathbb{E}_{y \sim \pi_\theta}\sum_{i=1}^L \log \pi_\theta(y^i \mid y^{-i})$ có dấu cộng và là kỳ vọng của **log pseudo-likelihood** $\log \text{PL}(y)$ theo Eq. 12. Số hạng thứ hai trừ log-xác suất điều kiện của phân phối đích $\tilde{q}$. Hai số hạng tạo thành kỳ vọng của log-tỷ số trong mục tiêu pseudo-KL. Phần diễn giải ngay dưới Eq. 12 trong bài báo gọi hạng đầu là âm log pseudo-likelihood. Dạng có dấu cộng ở đây khớp với Eq. 10 đã in. [PADRE Eq. 10 và Eq. 12](https://aclanthology.org/2026.eacl-long.257.pdf#page=5)
- Để dẫn xuất quy tắc gradient kiểu Policy Gradient (Sec. 8.1, Eqs. 17–20, trang 5525), PADRE xét hàm mục tiêu có **stop-gradient** ở kỳ vọng ngoài $y^{-i} \sim \pi_\theta(\cdot \mid x)$:

$$\mathcal{L}_i(\theta) := \mathbb{E}_{y^{-i} \sim \pi_\theta(\cdot \mid x)}^{\text{no-grad}}\left[\text{KL}\big(\pi_\theta(y_i \mid y_{-i}, x) \parallel q(y_i \mid y_{-i}, x)\big)\right]$$

Áp dụng đồng nhất thức score-function $\nabla_\theta \mathbb{E}_{p_\theta}[f] = \mathbb{E}_{p_\theta}[\nabla_\theta \log p_\theta \cdot f + \nabla_\theta f]$ cùng tính chất $\mathbb{E}_{p_\theta}[\nabla_\theta \log p_\theta] = 0$ (với $p_\theta(\cdot) = \pi_\theta(\cdot \mid y_{-i}, x)$), phần $\nabla_\theta \log p_\theta$ và hằng số $\log Z(y^{-i})$ triệt tiêu sạch, cho ra công thức gradient (Eq. 13 & Eq. 20, trang 5519 & 5525):

$$\nabla J_{\text{PKL}} = \mathbb{E}_{y^{-i} \sim \pi_\theta(\cdot \mid x)}^{\text{no-grad}} \mathbb{E}_{y_i \sim \pi_\theta(\cdot \mid y_{-i}, x)}\left[\nabla_\theta \log \pi_\theta(y_i \mid y_{-i}, x)\Big(\log \pi_\theta(y_i \mid y_{-i}, x) - \log \pi_{\text{ref}}(y_i \mid y_{-i}, x) - r(y)\Big)\right]$$

*(Lưu ý ký hiệu: ở Eq. 13 trang 5519 tác giả viết $\mathbb{E}_{y \sim \pi_\theta}$ gộp cho hai kỳ vọng ở Eq. 20 và bỏ ký hiệu $\beta$ khi gộp vào $r(y)$.)*

- Để ổn định hóa quá trình cập nhật trực tuyến với nhiều mẫu cho mỗi prompt như GRPO, PADRE đưa vào **advantage chuẩn hóa theo nhóm** $\widehat{A}$ (Eq. 1) và **cơ chế cắt ngưỡng tỷ số (clipping) + phạt KL điều kiện** ở từng vị trí $l \in \{1, \dots, |L|\}$ (Eq. 14, trang 5519):

$$\sum_{l=1}^{|L|} \min\left[\frac{\pi_\theta(y^l \mid y_{-l}, x)}{\pi_{\text{ref}}(y^l \mid y_{-l}, x)}\widehat{A},\; \text{clip}\left(\frac{\pi_\theta(y^l \mid y_{-l}, x)}{\pi_{\text{ref}}(y^l \mid y_{-l}, x)}, \epsilon\right)\widehat{A}\right] - \sum_{l=1}^{|L|} \beta D_{\text{KL}}\big(\pi_\theta(y^l \mid y_{-l}, x) \parallel \pi_{\text{ref}}(y^l \mid y_{-l}, x)\big)$$

*(Ghi chú ký hiệu: Eq. 14 trong bài báo in mẫu số tỷ số là $\pi_{\text{ref}}(y^l \mid y_{-l}, x)$ thay vì $\pi_{\theta_k}$ như trong công thức GRPO chuẩn ở Sec. 2; hai đại lượng này trùng nhau tại thời điểm khởi tạo $\pi_\theta \leftarrow \pi_{\text{ref}}$ ở đầu Algorithm 1.)*

- **Remark 1 (Ý nghĩa lý thuyết cốt lõi, trang 5519):** Nhìn bề ngoài, Eq. 14 giống như việc "thay thế likelihood trong GRPO bằng pseudo-likelihood". Tuy nhiên bài báo cảnh báo nếu chỉ thay kiểu tùy tiện (ad-hoc) vào PGRL, gradient thu được có thể bị chệch và không tương thích với bất kỳ hàm mục tiêu nào (Nota và Thomas, 2019). Đóng góp của PADRE là chứng minh một con đường lý thuyết chặt chẽ (thông qua Theorem 1, $J_{\text{PKL}}$ và Eq. 20) cho thấy việc tối ưu theo các phân phối điều kiện này **vẫn giữ nguyên nghiệm tối ưu toàn cục** của bài toán RL chuẩn hóa KL.

---

### B.3. Ước lượng xác suất điều kiện và các biến thể: PKL, PKL+, PKL-U, PKL-T

#### 1. Ước lượng một phân phối điều kiện đơn token (Sec. 4.3 & Sec. 8.2)
Để đánh giá $\pi_\theta(y^i \mid y_0^{-i}, x)$ trong dLLM (như LLaDA), PADRE tái sử dụng tính chất phân rã Markov của nhân nghịch (Eq. 15/21) nhưng áp dụng riêng cho **một vị trí $i$** thay vì toàn chuỗi như d1. Cụ thể, ta tạo chuỗi bị che đúng một vị trí $y_1 = y_0^{-i} \cup \{\text{[MASK]}_i\}$ (là mẫu hợp lệ từ quá trình thuận với $M = \{i\}$). Khai triển biên hóa qua các biến ẩn $y_{1:T}$ (Eq. 22, trang 5525):

$$\pi_\theta(w_i \mid y_{0,-i}) = \sum_{y_{1:T}} \pi_\theta(w_i \mid y_1) \pi_\theta(y_{1:T} \mid y_0^{-i})$$

Vì $y_1$ xấp xỉ tất định khi biết $y_0^{-i}$ (Footnote 3, trang 5525: một số hạng điều kiện đơn lẻ được dùng làm xấp xỉ), tổng suy biến thành một bước duy nhất (Eqs. 16, 23–25):

$$p_\theta(w_i \mid y_0^{-i}) = f_\theta(w_i \mid y_1)$$

#### 2. Đánh giá đồng thời nhiều vị trí bằng chuỗi mở rộng & Mặt nạ chú ý (Sec. 4.4)
Nếu chạy riêng lẻ từng vị trí $i = 1 \dots L$, ta mất $L$ lượt truyền thẳng (hoặc cần lấy mẫu ngẫu nhiên chỉ số $i$ dẫn tới hội tụ chậm hơn). Để tận dụng một lượt truyền thẳng qua Transformer, PADRE tận dụng tính bất biến vị trí (position invariance) của Transformer và xây dựng chuỗi mở rộng độ dài $K + 2L$ (Sec. 4.4, trang 5520):

$$\tilde{x} = x \oplus y^{1:L} \oplus m^{L+1:2L}$$

trong đó $m^{L+i}$ là token `[MASK]` được gán **chung position embedding** với vị trí $i$ của $y$: $\text{pos}(L+i) = \text{pos}(i)$, kết hợp với mặt nạ chú ý $\mathcal{M}$ thỏa mãn hai ràng buộc:
- **Ràng buộc (A):** Các hàng thuộc $x$ và $y^{1:L}$ **không được phép chú ý** (attend) tới bất kỳ hàng mask $L+1 : 2L$ nào $\implies$ trạng thái ẩn của $y^{1:L}$ giữ nguyên như khi không gắn thêm mask.
- **Ràng buộc (B):** Hàng mask $L+i$ được phép chú ý tới toàn bộ $x$, toàn bộ $y$ **trừ vị trí $i$**, và chính nó $L+i$, nhưng **không được chú ý** tới các hàng mask khác $L+j$ ($j \neq i$).

**Vấn đề nhiều tầng (Multi-layer leakage):** Tại tầng Transformer đầu tiên, hàng $L+i$ cho kết quả trùng khớp hoàn toàn với việc chạy denoiser $f_\theta$ trên đầu vào chỉ che vị trí $i$. Tuy nhiên, từ tầng thứ hai trở đi, mỗi token $y^j$ ($j \neq i$) ở tầng 1 đã kịp chú ý tới $y^i$, nên khi $L+i$ chú ý tới $y^j$ ở tầng 2, thông tin về $y^i$ bị rò rỉ gián tiếp (Sec. 4.4, trang 5520). Để giải quyết chi phí và hiện tượng này, bài báo đề xuất hai biến thể nhanh **PKL-U** và **PKL-T**, cùng biến thể tăng cường **PKL+**:

#### 3. Giải thích và so sánh 4 biến thể: PKL, PKL+, PKL-U, PKL-T

| Biến thể | Cơ chế xác suất điều kiện & mặt nạ | Hàm mục tiêu / Xấp xỉ tương ứng | Đặc điểm & Quan hệ với các phương pháp khác |
|---|---|---|---|
| **PKL** | Tính phân phối điều kiện đơn token $\pi_\theta(y^i \mid y^{-i}, x)$ không làm nhiễu prompt ($p_{\text{drop}}=0$). Có thể tính qua nhiều lượt hoặc ước lượng không chệch bằng cách chọn ngẫu nhiên vị trí $i$ kết hợp gradient accumulation (Sec. 4.3, Sec. 5, Sec. 10). | Tối ưu $J_{\text{PKL}}$ (Eqs. 10, 14) với $p_\theta(y^i \mid y^{-i}, x) \approx f_\theta(y^i \mid y_1)$. | Chính xác nhất trong nhóm PADRE (KL điều kiện trung bình $\lesssim 1$ trên GSM8K/MATH500, Fig. 2). Chi phí thô $K\times$ so với d1 nếu quét đủ $K$ vị trí block, giảm được bằng MC index sampling. |
| **PKL+** | Giống PKL nhưng bổ sung **Prompt Perturbation** (Sec. 4.4, Sec. 5, Sec. 9.1): mỗi token trong prompt $x = [x^1, \dots, x^K]$ bị thay bằng `[MASK]` độc lập với xác suất $p_{\text{drop}} = 0.15$ khi tính log-xác suất. | Tối ưu Eq. 14 trên prompt nhiễu $x' = x_{\text{dr}}$ và $y^{-i}$. | Hoạt động như dropout-based augmentation giúp chính quy hóa (regularization) và tổng quát hóa tốt hơn. Đạt kết quả cao nhất ở Table 1 (87.3 GSM8K, 42.4 MATH500, 44.3 MATH). |
| **PKL-U** | Chọn một tập con chỉ số $U \subseteq \{1, \dots, L\}$, che toàn bộ sự chú ý từ $j \in [1, L]$ tới $j' \in U$ trong phần $y$ và giữa các vị trí thuộc $U$ trong mask (Sec. 4.4 & Sec. 9.2). | Xấp xỉ block mean-field (Eq. 31): $\pi_\theta(y^U \mid y^{-U}, x) \approx \prod_{j \in U} \tilde{\pi}_\theta(y^j \mid y^{-U}, x)$ bằng một bước giải mask đồng thời cho $U$. | **Nội suy điều chỉnh được** (Sec. 9.2): khi $U = \{1,\dots,L\}$ thì **trùng khớp hoàn toàn với d1 / diffu-GRPO**; khi $\|U\|=1$ quét qua mọi vị trí thì **khôi phục đúng PKL đầy đủ**. Thời gian mỗi bước tương đương d1 (Sec. 10). |
| **PKL-T** | Ghi lại thứ tự bước $t_i$ mà tại đó token $i$ được mở khóa (unmasked) trong quá trình sinh mẫu; đặt $U_i = \{j : t_j > t_i\}$ là tập các token đã mở khóa trước $i$. Hàng mask $m_{L+i}$ chỉ được chú ý tới self, prompt $x$, và các vị trí $U_i$ (Sec. 4.4 & Sec. 9.2). | Xấp xỉ theo quỹ đạo (Eqs. 32–33): $\pi_\theta(y^i \mid y^{-i}, x) \approx \tilde{\pi}_\theta(y^i \mid y^{U_i}, x)$, tạo tích giả hợp lý $\prod_{i=1}^L \pi_\theta(y^i \mid y^{U_i}, x)$. | Một bước giải mask duy nhất giống kiểu tự hồi quy theo thứ tự giải nhiễu. Nếu thay thứ tự sinh mẫu bằng hoán vị ngẫu nhiên $\sigma$, biểu thức quy về **random-order autoregressive ELBO** của Hoogeboom et al. (2021). Thời gian mỗi bước ngang d1 (Sec. 10). |

*(Ghi chú trực giác quan trọng từ Sec. 4.4, trang 5520: Khác với quá trình giải mã lúc suy luận, việc tính các xác suất điều kiện của phân phối đồng thời $\pi_\theta(y^i \mid y^{-i}, x)$ trong PKL cho phép và **bắt buộc** token $i$ được chú ý tới cả các token "tương lai" thuộc $y^{-i}$ theo bất kỳ thứ tự giải mã nào.)*

---

### B.4. Thuật toán huấn luyện (Algorithm 1), Sơ đồ Pipeline và Input/Output từng thành phần

#### 1. Thuật toán huấn luyện (Algorithm 1, trang 5521)
1. Khởi tạo chính sách học $\pi_\theta \leftarrow \pi_{\text{ref}}$.
2. Lặp cho đến khi hội tụ:
   - Lấy mẫu một prompt $x \sim \mathcal{D}$.
   - Sinh $G$ câu trả lời $y^i \sim \pi_\theta(\cdot \mid x)$ ($i \in [G]$) thông qua quá trình khử nhiễu lặp của dLLM (với PKL-T cần lưu lại thứ tự mở khóa $t_k$).
   - Với mỗi $y^i$, tính phần thưởng kết hợp (định dạng + độ đúng) $r(x, y^i)$.
   - Chuẩn hóa phần thưởng trong nhóm $G$ theo Eq. 1 để thu được advantage $\widehat{A}^i$ (ký hiệu $\hat{r}(\pi_\theta)$ trong Algorithm 1).
   - Tạo prompt nhiễu $x'$ bằng cách che ngẫu nhiên các token trong $x$ với xác suất $p$ ($p=0.15$ với PKL+; $p=0$ với PKL không nhiễu).
   - Tính $\log \pi_\theta(y_k^i \mid x', y_{-k}^i)$ và $\log \pi_{\text{ref}}(y_k^i \mid x', y_{-k}^i)$ (hoặc qua xấp xỉ PKL-U / PKL-T).
   - Cập nhật $\pi_\theta$ bằng gradient ascent trên hàm mục tiêu Eq. 14 (triển khai bằng AdamW).

#### 2. Sơ đồ Pipeline tổng thể và Sơ đồ cơ chế Augmented Sequence / Attention Mask

```mermaid
flowchart TD
    D["Prompt Dataset D"] -->|"Sample prompt x (len K)"| Gen["Masked dLLM Sampler pi_theta"]
    Gen -->|"Iterative denoising from [MASK]^L"| Y["G completions y^1..y^G (len L) + unmask order t_i"]
    Y --> Rew["Composite Reward Function (Format + Correctness)"]
    D -.->|"Prompt x"| Rew
    Rew -->|"Scalars r(x, y^i)"| Adv["GRPO Group Normalizer (Eq. 1)"]
    Adv -->|"Group advantages A_hat^i"| Obj["Eq. 14 Clipped Surrogate + Conditional KL Loss"]
    D -->|"Prompt x"| Pert{"Prompt Perturbation? (PKL+ p_drop=0.15)"}
    Pert -->|"PKL+: masked x' / Others: x"| Est["Conditional Log-Prob Estimator (pi_theta & frozen pi_ref)"]
    Y -->|"Completions y^i (+ t_i if PKL-T)"| Est
    Est -->|"PKL: single-token conditionals f_theta(y^k | y_1)"| Obj
    Est -->|"PKL-U: block mean-field on subset U (Eq. 31)"| Obj
    Est -->|"PKL-T: trajectory mask U_i={j: t_j > t_i} (Eq. 32)"| Obj
    Obj -->|"Gradient step (AdamW, cosine LR)"| Upd["Update policy parameters theta"]
    Upd -->|"Next iteration"| Gen
```

```mermaid
flowchart LR
    subgraph Input["Augmented Input Sequence x_tilde (length K + 2L)"]
        X["Prompt tokens x (0..K-1)"]
        Y["Completion y^{1:L} (K..K+L-1, pos K..K+L-1)"]
        M["Appended [MASK] tokens m^{L+1:2L} (tied pos K..K+L-1)"]
    end

    subgraph Mask["Attention Mask M Constraints (Sec. 4.4)"]
        CA["Constraint (A): x and y^{1:L} CANNOT attend to masks m^{L+1:2L}"]
        CB["Constraint (B) - PKL: mask L+i attends to x, y^{-i}, self L+i (not y^i, not L+j)"]
        CU["PKL-U: mask subset U in y and between masks in U (Eq. 31)"]
        CT["PKL-T: mask L+i attends to x, self L+i, and y^{U_i} where t_j > t_i (Eq. 32)"]
    end

    Input --> Mask
    Mask -->|"Read logits at rows L+1..2L"| Out["Conditional Logits for J_PKL / Eq. 14"]
```

#### 3. Bảng đặc tả Input / Output từng thành phần trong Pipeline

| Thành phần | Đầu vào (Input) | Cơ chế xử lý chính | Đầu ra (Output) |
|---|---|---|---|
| **1. Masked dLLM Sampler ($\pi_\theta$)** | Prompt $x = (x^1, \dots, x^K)$ và chuỗi khởi tạo toàn `[MASK]` độ dài $L$. | Khử nhiễu lặp từ $t=1 \to 0$ theo phân phối nghịch (Sec. 2.1, Sec. 9.1). | Nhóm $G$ câu trả lời $y^i \in \mathcal{V}^L$ (và mảng bước mở khóa $\{t_k\}_{k=1}^L$ nếu dùng PKL-T). |
| **2. Composite Reward Function** | Cặp $(x, y^i)$ với $i \in \{1, \dots, G\}$. | Đánh giá kết hợp định dạng (formatting) và độ đúng đáp án (correctness) theo Zhao et al. (2025) (Sec. 5). | Tập điểm thưởng vô hướng $\{r(x, y^1), \dots, r(x, y^G)\}$. |
| **3. GRPO Advantage Normalizer** | Tập điểm thưởng $\{r(x, y^i)\}_{i=1}^G$. | Chuẩn hóa trung bình và độ lệch chuẩn trong nhóm theo Eq. 1. | Advantage ở mức câu trả lời $\widehat{A}^i \in \mathbb{R}$ gán chung cho mọi token của $y^i$. |
| **4. Prompt Perturbation Module** | Prompt gốc $x$ độ dài $K$, xác suất rơi $p_{\text{drop}}$. | Thay độc lập từng token $x^k$ bằng `[MASK]` với xác suất $p_{\text{drop}}$ ($0.15$ cho PKL+, $0$ cho cấu hình không nhiễu). | Prompt nhiễu $x' \in (\mathcal{V} \cup \{\text{[MASK]}\})^K$. |
| **5. Conditional Likelihood Estimator ($\pi_\theta, \pi_{\text{ref}}$)** | $(x', y^i)$, chọn biến thể (`PKL`, `PKL-U`, `PKL-T`), tham số $f_\theta$ và $f_{\text{ref}}$. | Dùng $y_1 = y^{-k} \cup \{\text{[MASK]}_k\}$ hoặc chuỗi mở rộng $\tilde{x}$ với mặt nạ $\mathcal{M}$ / $\mathcal{M}_U$ / $\mathcal{M}_T$. | Ma trận log-xác suất điều kiện $\log \pi_\theta(y_k^i \mid y_{-k}^i, x')$ và $\log \pi_{\text{ref}}(y_k^i \mid y_{-k}^i, x')$. |
| **6. Eq. 14 Surrogate & Optimizer** | Log-xác suất điều kiện từ $\pi_\theta, \pi_{\text{ref}}$ và advantage $\widehat{A}^i$. | Tính tỷ số $\pi_\theta / \pi_{\text{ref}}$, cắt ngưỡng $\epsilon$, trừ $\beta D_{\text{KL}}$ điều kiện (Eq. 14) và cập nhật bằng AdamW + cosine annealing. | Tham số cập nhật $\theta_{\text{new}}$ cho vòng lặp tiếp theo. |

---

### B.5. Phân biệt Lập luận Lý thuyết chặt chẽ và Các Xấp xỉ khi Triển khai

Để không nhầm lẫn giữa phần chứng minh toán học của PADRE và các kỹ thuật kỹ thuật hóa khi đưa vào huấn luyện thực tế, bảng sau tách bạch rõ hai lớp này:

| Khía cạnh | Lập luận lý thuyết chặt chẽ trong bài báo | Xấp xỉ / Heuristic khi triển khai thực tế | Hệ quả & Mức độ kiểm chứng |
|---|---|---|---|
| **1. Tương đương tối ưu hóa RLHF** | Tối đa hóa $J_\beta(\pi_\theta)$ tương đương tối thiểu hóa $D_{\text{KL}}(\pi_\theta \parallel q)$ (Eqs. 26–30). Theo **Theorem 1**, với hai phân phối có full support, khớp mọi phân phối điều kiện đơn token kéo theo khớp phân phối chung. | Full support là giả định trên miền chuỗi đang xét. Temperature scaling chỉ đổi trọng số giữa các lựa chọn còn trong miền lấy mẫu. Top-k hoặc mask cứng có thể gán xác suất 0 cho các lựa chọn bị loại. | PoC Phần 1 kiểm tra các đẳng thức trên một miền rời rạc có xác suất dương. Sai lệch của đẳng thức ở cỡ $10^{-16}$ và KL sau tối ưu nhỏ hơn $10^{-5}$. |
| **2. Hàm mục tiêu $J_{\text{PKL}}$ & Triệt tiêu $Z$** | Đánh trọng số $\pi_\theta(y^{-i})$ (Eqs. 5–10) + đặt **stop-gradient** ở kỳ vọng ngoài $y^{-i}$ (Eq. 17) cho ra Eq. 20: hàm phân hoạch điều kiện $Z(y^{-i})$ tự triệt tiêu nhờ $\mathbb{E}[\nabla \log p_\theta] = 0$. | Khi chuyển sang Algorithm 1 (Eq. 14), thay quy tắc gradient thuần (Eq. 13/20) bằng **GRPO group-normalized advantage** $\widehat{A}$, **ratio clipping** $\epsilon$, và trừ tường minh $\beta D_{\text{KL}}$ từng token. | Eq. 14 ổn định huấn luyện trực tuyến nhưng về hình thức thay thế gradient lý thuyết thuần bằng surrogate kiểu PPO/GRPO. |
| **3. Tính xác suất điều kiện $\pi_\theta(y^i \mid y^{-i})$** | Định nghĩa đúng là phân phối điều kiện biên của phân phối đồng thời cảm sinh từ toàn bộ quá trình khuếch tán (tổng qua $y_{1:T}$, Eq. 22). | Xấp xỉ bằng **một bước giải nhiễu duy nhất** $f_\theta(w_i \mid y_1)$ với $y_1 = y_0^{-i} \cup \{\text{[MASK]}_i\}$ (Eqs. 16, 25, Footnote 3). | Fig. 2 cho thấy KL điều kiện giảm xuống $\lesssim 1$ (tốt hơn nhiều so với 2.87–3.15 của d1) nhưng **chưa bằng 0**; chính tác giả nêu đây là hạn chế lý thuyết ở Sec. 7. |
| **4. Truyền thẳng song song nhiều vị trí ($\tilde{x}$)** | Với Transformer **1 tầng**, ghép vị trí và áp dụng Ràng buộc (A), (B) của $\mathcal{M}$ cho cùng kết quả với cách che riêng từng token (Sec. 4.4). | Với Transformer **nhiều tầng**, $y^j$ có thể mang thông tin về $y^i$ từ tầng trước. Khi vị trí mask đọc $y^j$, thông tin về token cần che có thể bị lộ. **PKL-U** và **PKL-T** dùng các ngữ cảnh khác để xấp xỉ điều kiện. | Sai lệch logit tối đa trong PoC là $2.38\times 10^{-7}$ ở 1 tầng và $1.60\times 10^{-2}$ ở 2 tầng. Trong paper, PKL-U và PKL-T đều thấp hơn PKL trên GSM8K và 6 cấu hình sinh mã. Cả hai lại cao hơn PKL trên MATH500 và MATH. [PADRE Bảng 1](https://aclanthology.org/2026.eacl-long.257.pdf#page=9) · [Bảng 2](https://aclanthology.org/2026.eacl-long.257.pdf#page=15) |
| **5. Lấy mẫu chỉ số vị trí (MC Sampling)** | $J_{\text{PKL}}$ là tổng trên $i=1..L$; chọn ngẫu nhiên $i$ và nhân hệ số cho ước lượng gradient **không chệch** (unbiased, Sec. 4.4 & Sec. 10). | Dùng gradient accumulation qua các lần lấy mẫu ngẫu nhiên $i$ (hoặc tập $U$) để giảm chi phí từ $K\times$ xuống gần tương đương d1 mỗi bước. | Ở ngân sách FLOP rất thấp (Fig. 4), PKL tạm thời kém hơn d1 do mới cập nhật ít vị trí, nhưng vượt lên khi tổng FLOP tăng. |
| **6. Prompt Perturbation (PKL+)** | Không bắt buộc trong chứng minh Theorem 1 hay $J_{\text{PKL}}$ (bản không nhiễu PKL đã đạt điều kiện tối ưu). | Che ngẫu nhiên token trong prompt $x$ với $p_{\text{drop}} = 0.15$ (kế thừa từ Zhao et al., 2025) như dropout regularization. | Đem lại mức tăng thực nghiệm rõ rệt nhất trên toán học (+1.7% GSM8K, +1.5% MATH500, +2.7% MATH so với PKL ở Table 1). |

---

## Phần C. Thực nghiệm, Chi phí tính toán, Hạn chế và Khả năng kế thừa

### C.1. Tổng hợp Model, Dataset, Baseline và Cấu hình huấn luyện trong bài báo

| Hạng mục | Thông tin ghi nhận trực tiếp trong bài báo PADRE |
|---|---|
| **Mô hình nền (Base Model)** | **LLaDA-8B** (Nie et al., 2025), sử dụng lịch trình nhiễu tuyến tính $\alpha_t = 1 - t$. [Repo chính thức của LLaDA](https://github.com/ML-GSAI/LLaDA) · [PADRE §5](https://aclanthology.org/2026.eacl-long.257.pdf#page=8) · [§9.1](https://aclanthology.org/2026.eacl-long.257.pdf#page=14) |
| **Tập dữ liệu Toán học** | 1) **[GSM8K](https://huggingface.co/datasets/openai/gsm8k)** (Cobbe et al., 2021): toán lời văn cấp tiểu học nhiều bước.<br>2) **[MATH](https://huggingface.co/datasets/EleutherAI/hendrycks_math)** (Hendrycks et al., 2021): tập bài toán cấp độ cao.<br>3) **[MATH500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500)** (Lightman et al., 2023): tập con tuyển chọn của MATH.<br>*(Tất cả dùng split có sẵn trên Hugging Face, Sec. 9.1, trang 5527).* |
| **Tập dữ liệu Sinh mã nguồn** | 1) **[HumanEval](https://huggingface.co/datasets/openai/openai_humaneval)** (Chen, 2021) — đánh giá tại các độ dài chuỗi sinh `128`, `256`, `512` (Table 2).<br>2) **[MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp)** (Austin et al., 2021b) — đánh giá tại các độ dài chuỗi sinh `128`, `256`, `512` (Table 2). |
| **Các Baseline đối chứng** | **Dream 7B** (Ye et al., 2025), **VRPO** (Zhu et al., 2025), **wd1** (Tang et al., 2025), **LLaDA-8B** gốc và các biến thể hậu huấn luyện **+ SFT**, **+ diffu-GRPO**, **+ d1-LLaDA** (Zhao et al., 2025). PADRE lấy các điểm đối chứng từ những công trình trước. [Dream 7B](https://arxiv.org/abs/2508.15487) · [VRPO](https://arxiv.org/abs/2505.19223) · [wd1](https://arxiv.org/abs/2507.08838) · [d1](https://arxiv.org/abs/2504.12216) · [PADRE Bảng 1](https://aclanthology.org/2026.eacl-long.257.pdf#page=9) · [Bảng 2](https://aclanthology.org/2026.eacl-long.257.pdf#page=15) |
| **Mã nguồn nền tham chiếu** | PADRE dựa trên codebase và siêu tham số của d1 (Zhao et al., 2025). Bài báo không công bố repository riêng cho PADRE. [Repo chính thức của d1](https://github.com/dllm-reasoning/d1) · [PADRE §5, chú thích 2](https://aclanthology.org/2026.eacl-long.257.pdf#page=8) |
| **Phương pháp đánh giá & Reward** | **0-shot prompting** theo đúng các prompt của Zhao et al. (2025). **Composite reward** kết hợp phần thưởng định dạng (formatting) và độ đúng (correctness). [PADRE §5](https://aclanthology.org/2026.eacl-long.257.pdf#page=8) · [Bài báo d1](https://arxiv.org/abs/2504.12216) |
| **Phần cứng & Cấu hình huấn luyện** | Máy Lambda Labs với **8 GPU NVIDIA A100-80GB**. Dùng AdamW với $\beta_1 = 0.9$, $\beta_2 = 0.99$ và learning rate $5 \times 10^{-6}$ theo lịch cosine. Huấn luyện 10.000 bước và dừng sớm theo tập validation. PKL+ che token của prompt với xác suất $p = 0.15$. [PADRE §9.1](https://aclanthology.org/2026.eacl-long.257.pdf#page=14) |
| **Chi tiết bài báo KHÔNG nêu trực tiếp** | Bài báo không ghi tường minh kích thước nhóm $G$, hệ số $\beta$ của KL, ngưỡng cắt $\epsilon$, batch size, kích thước block $K$, số bước khử nhiễu khi sinh mẫu và việc dùng LoRA/PEFT hay full fine-tuning. [PADRE §5](https://aclanthology.org/2026.eacl-long.257.pdf#page=8) · [§9.1](https://aclanthology.org/2026.eacl-long.257.pdf#page=14) |

---

### C.2. Kết quả thực nghiệm và Chi phí tính toán

#### 1. Độ chính xác của xấp xỉ phân phối ([PADRE §5 và Hình 2, trang 5521](https://aclanthology.org/2026.eacl-long.257.pdf#page=8))
PADRE dùng các tập con nhỏ của GSM8K và MATH500 do chi phí tính phân phối tham chiếu cao. Hình 2 báo cáo hai đại lượng KL khác nhau.

- **d1 (one-step mean-field):** KL giữa phân phối chung tham chiếu và xấp xỉ mean-field đạt **2,87** trên GSM8K và **3,15** trên MATH500.
- **PKL, PKL-U và PKL-T:** KL trung bình giữa các phân phối có điều kiện theo từng token của phân phối tham chiếu và của mỗi xấp xỉ. PKL không che prompt có KL điều kiện trung bình xấp xỉ **1** hoặc thấp hơn. PKL-U và PKL-T có KL điều kiện cao hơn PKL trong phép đo này, và thứ tự giữa hai biến thể thay đổi theo tập dữ liệu.

Các trị số trên cho biết sai số của từng phép xấp xỉ đối với đại lượng đang đo. So sánh trực tiếp các trị số của d1 với các biến thể PKL cần cùng một đại lượng KL.

#### 2. Kết quả trên các benchmark toán học ([PADRE Bảng 1, trang 5522](https://aclanthology.org/2026.eacl-long.257.pdf#page=9))

| Method | GSM8K | MATH500 | MATH |
|---|---:|---:|---:|
| Dream 7B | 81.1 | N/A | 42.9 |
| VRPO | 83.3 | 36.8 | 42.6 |
| wd1 | 82.3 | 39.0 | N/A |
| LLaDA 8B | 78.3 | 36.2 | 38.9 |
| + SFT | 81.1 | 34.8 | N/A |
| + diffu-GRPO | 81.9 | 39.2 | N/A |
| + d1-LLaDA | 82.1 | 40.2 | N/A |
| **PKL-U** | 83.6 | 41.9 | 43.2 |
| **PKL-T** | 84.8 | 41.2 | 43.0 |
| **PKL** | 85.6 | 40.9 | 41.6 |
| **PKL+** | **87.3** | **42.4** | **44.3** |

*(Các ô `N/A` do công trình gốc tương ứng không báo cáo số liệu trên tập đó.)*

**Nhận xét chính từ Table 1:**
- Tất cả 4 biến thể của PADRE đều vượt trội LLaDA 8B gốc và vượt `d1-LLaDA` trên cả GSM8K lẫn MATH500.
- **PKL+** đạt kết quả cao nhất ở cả 3 tập toán: vượt `d1-LLaDA` **+5.2 điểm** trên GSM8K (87.3 vs. 82.1), **+2.2 điểm** trên MATH500 (42.4 vs. 40.2), và vượt Dream 7B trên MATH (44.3 vs. 42.9).
- Đáng chú ý, trên MATH500 và MATH, hai biến thể nhanh **PKL-U** (41.9 / 43.2) và **PKL-T** (41.2 / 43.0) thậm chí đạt điểm cao hơn **PKL** chưa nhiễu prompt (40.9 / 41.6), nhưng vẫn thấp hơn **PKL+** (42.4 / 44.3).
- Trên đường cong huấn luyện GSM8K, reward của PADRE tăng ổn định và duy trì cao hơn `d1-LLaDA` từ khoảng bước 1.000 đến 8.000. [PADRE Hình 3, trang 5527](https://aclanthology.org/2026.eacl-long.257.pdf#page=14)

#### 3. Kết quả trên các benchmark sinh mã nguồn ([PADRE Bảng 2, trang 5528](https://aclanthology.org/2026.eacl-long.257.pdf#page=15))

| Model | HumanEval (128) | HumanEval (256) | HumanEval (512) | MBPP (128) | MBPP (256) | MBPP (512) |
|---|---:|---:|---:|---:|---:|---:|
| LLaDA-8B | 21.3 | 32.3 | 32.9 | 40.1 | 39.7 | 41.2 |
| + d1 | 31.1 | 32.9 | 37.8 | 40.5 | 44.7 | 42.8 |
| **+ PKL** | **32.7** | **36.2** | **38.6** | **41.9** | **47.4** | **45.4** |
| + PKL-U | 32.4 | 34.1 | 38.0 | 40.6 | 46.6 | 43.4 |
| + PKL-T | 32.5 | 33.4 | 37.9 | 40.3 | 45.1 | 43.2 |

*(Theo Footnote 4 trang 5528, kết quả baseline được trích từ Zhao et al., 2025; Table 2 không báo cáo riêng hàng `PKL+`.)*

**Nhận xét từ Bảng 2.** **PKL** đạt điểm cao nhất ở cả 6 cấu hình. **PKL-U** vượt LLaDA-8B gốc và d1 ở cả 6 cấu hình. **PKL-T** vượt LLaDA-8B gốc ở cả 6 cấu hình và vượt d1 ở 5/6 cấu hình. Ở **MBPP với 128 token**, PKL-T đạt **40,3%**, thấp hơn **40,5%** của d1 đúng **0,2 điểm phần trăm**. [PADRE Bảng 2](https://aclanthology.org/2026.eacl-long.257.pdf#page=15)

#### 4. Chi phí tính toán và so sánh theo cùng ngân sách FLOP ([PADRE §10 và Hình 4, trang 5529](https://aclanthology.org/2026.eacl-long.257.pdf#page=16))
- **Chi phí thô (Naive):** Đánh giá đầy đủ PKL tốn gấp **$K$ lần** tính toán so với 1 lượt truyền của d1/diffu-GRPO (với $K$ là kích thước block).
- **Giảm tải bằng Monte Carlo & Gradient Accumulation:** Do $J_{\text{PKL}}$ là tổng tuyến tính theo từng vị trí token, việc lấy mẫu ngẫu nhiên các chỉ số $i$ (hoặc các tập con $U$ ở PKL-U) kết hợp gradient accumulation cho phép thu về ước lượng gradient không chệch chỉ trong một backward pass.
- **Chi phí của PKL-U và PKL-T:** Cả hai biến thể đều tiêu tốn thời gian mỗi bước **tương đương với d1**, vì phần tính toán cốt lõi giống d1 và thay đổi ở mặt nạ chú ý ảnh hưởng rất nhỏ lên chi phí tính gradient.
- **Hiệu năng cân bằng FLOP (Fig. 4 trên GSM, trục hoành lên tới $> 8 \times 10^{19}$ FLOPs):** Tại mức FLOP rất thấp, **d1 vượt trội hơn** vì PKL khi đó mới chọn ngẫu nhiên được ít vị trí token. Khi ngân sách FLOP tăng lên và mô hình đã cập nhật gradient qua đủ nhiều vị trí token, **PKL vượt lên và duy trì ưu thế rõ rệt** so với d1.

---

### C.3. Hạn chế trong paper ([PADRE §7, trang 5522](https://aclanthology.org/2026.eacl-long.257.pdf#page=9) và quan sát về khả năng tái lập)

1. **Mở rộng quy mô có cơ sở lý thuyết (Theoretically principled scaling – Sec. 7, trang 5522):** Đây là hạn chế lớn nhất được chính tác giả thừa nhận. Các heuristic xấp xỉ xác suất điều kiện một bước vẫn gặp vấn đề lý thuyết tương tự Nie et al. (2025) và Zhao et al. (2025) (tồn tại sai lệch giữa phân phối điều kiện xấp xỉ và phân phối điều kiện đúng từ quá trình khuếch tán nhiều bước; rò rỉ thông tin khi mở rộng augmented sequence cho Transformer nhiều tầng).
2. **Phạm vi tập dữ liệu còn hạn chế (Sec. 7):** Thực nghiệm mới chỉ kiểm tra trên một số tập toán học và sinh mã phổ biến; đặc biệt bài báo lưu ý các tác vụ đòi hỏi **nhiều bước suy luận dài** như **Sudoku** (vốn đã khó với các dLLM trước đó) có thể làm trầm trọng hơn sai số của phép xấp xỉ phân phối điều kiện.
3. **Khoảng trống tái lập quan sát trực tiếp trong bài báo:**
   - Bài báo dẫn tới mã nguồn d1 và còn thiếu thông tin về một số siêu tham số RL ($G$, $\beta$, $\epsilon$, batch size, block size $K$). [PADRE §5 và chú thích 2](https://aclanthology.org/2026.eacl-long.257.pdf#page=8) · [Cấu hình huấn luyện, §9.1](https://aclanthology.org/2026.eacl-long.257.pdf#page=14) · [Repo d1](https://github.com/dllm-reasoning/d1)
   - Đánh giá KL ở Hình 2 chỉ dùng một tập con nhỏ của dữ liệu test do chi phí tính xác suất thật của dLLM. [PADRE Hình 2 và chú thích 1](https://aclanthology.org/2026.eacl-long.257.pdf#page=8)
   - Thực nghiệm gốc dùng **8 GPU A100-80GB** và 10.000 bước. Cấu hình này vượt tài nguyên nhóm đã khảo sát cho LM49. [PADRE §9.1](https://aclanthology.org/2026.eacl-long.257.pdf#page=14) · [Khảo sát kỹ thuật LM49](03_TECHNICAL_SURVEY.md)

---

### C.4. Khả năng kế thừa và đơn giản hóa cho nhóm LM49

Các phương án dưới đây xuất phát từ khảo sát PADRE. Cấu hình LM49 dùng cho GĐ2 được ghi trong [Master Design](06_MASTER_DESIGN.md).

| Thành phần của PADRE | Đề xuất xử lý cho LM49 | Cơ sở lý giải |
|---|---|---|
| **Hàm mục tiêu $J_{\text{PKL}}$ và Eq. 14** | Kế thừa cách tính điểm có điều kiện và cấu trúc loss có clipping. LM49 dùng `old_logp` của policy lúc sinh rollout làm mẫu số của tỷ số. | Giữ cố định snapshot khi dùng lại rollout. Nếu thử KL, policy tham chiếu được đóng băng riêng. Ở E5, đặt hệ số KL và weight decay bằng 0 để kiểm tra cập nhật từ reward. [Pipeline huấn luyện của LM49](06_MASTER_DESIGN.md#4-pipeline-huấn-luyện) |
| **Ước lượng điều kiện một bước $f_\theta(w_i \mid y_1)$** | **Kế thừa trực tiếp**. | Là cơ chế chuẩn duy nhất để đọc xác suất điều kiện từ denoiser LLaDA/dLLM mà không phải lấy tổng qua quỹ đạo $y_{1:T}$. |
| **Prompt Perturbation ($p_{\text{drop}} = 0.15$, PKL+)** | Giữ làm phương án mở rộng. Cấu hình so sánh ban đầu của LM49 đặt xác suất che prompt bằng 0 cho cả sampled PKL và adapted diffu-GRPO. | Hai lượt chạy giữ cùng prompt để so sánh cách tính điểm token. Trong PADRE, PKL+ cao hơn PKL lần lượt 1,7, 1,5 và 2,7 điểm phần trăm trên GSM8K, MATH500 và MATH. [PADRE Bảng 1](https://aclanthology.org/2026.eacl-long.257.pdf#page=9) · [Thiết kế đối chứng của LM49](06_MASTER_DESIGN.md#2-model-dữ-liệu-và-đối-chứng) |
| **MC Index Sampling + Gradient Accumulation / PKL-U / PKL-T** | **Kế thừa có chọn lọc / Đơn giản hóa:** ưu tiên **MC Index Sampling** hoặc **PKL-U** (hoặc **PKL-T**) thay cho quét đủ toàn bộ $L$ vị trí mỗi bước. | Quét đủ $L$ vị trí tốn $L\times$ (hoặc $K\times$) forward pass; MC sampling giữ tính không chệch với 1–vài chỉ số mỗi bước, còn PKL-U / PKL-T tốn thời gian mỗi bước tương đương baseline `d1`. |
| **Baseline đối chứng tối thiểu** | **Kế thừa thiết lập so sánh với `d1` / `diffu-GRPO`** (và mô hình nền chưa fine-tune). | PADRE dùng chung khung thực nghiệm với `d1`; việc so sánh trực tiếp PADRE (ví dụ PKL+ / PKL-MC / PKL-U) với `d1` trên cùng model, dataset và ngân sách FLOP/GPU giúp kiểm chứng công bằng giá trị của pseudo-likelihood. |
| **Quy mô mô hình, độ dài chuỗi và số bước (8B / 10k steps / 5 benchmarks)** | **Đơn giản hóa theo kết quả khảo sát kỹ thuật (Task của người 3 & 4).** | Khuyến nghị thu gọn phạm vi benchmark (ví dụ tập trung 1–2 benchmark toán nhẹ như GSM8K / tập con), giảm số bước sinh mẫu / độ dài sinh / số lượng $G$, và cân nhắc fine-tune tiết kiệm bộ nhớ nếu phần cứng hạn chế (chốt cụ thể trong `04_SOLUTION_DESIGN.md` và `06_MASTER_DESIGN.md`). |

---

### C.5. Kết quả kiểm chứng công thức bằng PoC nhỏ

Để kiểm chứng độc lập các công thức toán học và cơ chế triển khai của PADRE trước khi bước vào GĐ2, nhóm đã xây dựng bộ PoC tự chứa bằng PyTorch trên CPU tại [padre_poc.py](../../poc/scripts/padre_poc.py) cùng 19 ca kiểm thử `pytest` tại [test_padre_poc.py](../../poc/scripts/test_padre_poc.py) (chi tiết đầy đủ tại [PADRE_POC_EVIDENCE.md](../../poc/PADRE_POC_EVIDENCE.md)). Các kết quả thực đo sau khi chạy `python poc/scripts/padre_poc.py` và `python -m pytest -v poc/scripts/test_padre_poc.py` (`19 passed in 9.14s`, `seed=42`, `PyTorch 2.15.0+cpu`):

1. **Kiểm chứng toán học chính xác trên không gian rời rạc ($\mathcal{V}^L$, $V=3, L=3, \beta=0.5$):**
   - Đồng nhất thức RLHF $\leftrightarrow D_{\text{KL}}(\pi_\theta \parallel q)$ (Eqs. 28–30): sai lệch tối đa **`1.180e-16`**.
   - Công thức conditional tilting (Eq. 11): sai lệch tối đa **`2.220e-16`**.
   - Đẳng thức $J_{\text{PKL}}$ (Eq. 5 vs. Eq. 10): sai lệch **`0.000e+00`**; cả Eq. 4 và Eq. 5 đều bằng `0.000e+00` tại $\pi_\theta = q$ và dương chặt (`19.052117` và `2.079748`) khi $\pi_\theta \neq q$ (xác nhận Theorem 1).
   - Triệt tiêu hàm phân hoạch trong gradient (Eq. 17 vs. Eq. 20 không dùng $Z$ hay $Z(y^{-i})$): sai lệch gradient tối đa **`1.041e-16`**.
   - Hội tụ về nghiệm tối ưu RLHF khi chỉ dùng gradient Eq. 20 không chứa $Z$ (600 bước Adam từ $\pi_{\text{ref}}$): $D_{\text{KL}}(\pi_\theta \parallel q)$ hội tụ xuống **`6.014e-06`**, sai khác xác suất tối đa **`4.146e-04`**.
   - Lấy mẫu ngẫu nhiên chỉ số vị trí theo Monte Carlo ($N = 2000$): sai số tương đối $L_2$ của gradient đạt **`7.598e-03`**.

2. **Kiểm chứng cơ chế Masked Diffusion Transformer & Attention Mask (Sec. 4.4, Sec. 9.2):**
   - Chuỗi mở rộng $\tilde{x} = x \oplus y^{1:L} \oplus m^{L+1:2L}$ với tied position embeddings và mặt nạ $\mathcal{M}$ cho Transformer **1 tầng** khớp với $L$ lượt truyền tách biệt ở mức **`2.384e-07`**.
   - Trên Transformer **2 tầng**, sự rò rỉ gián tiếp qua $y^j$ tạo ra sai lệch **`1.599e-02`**, tái xác nhận trực tiếp lập luận của Sec. 4.4.
   - **PKL-U** (Eq. 31) cho cùng log-prob tại các vị trí với xấp xỉ mean-field một bước của d1 khi $U$ gồm toàn bộ vị trí. Khi $U$ chỉ gồm một vị trí, phép tính trả về log-prob của vị trí đó. PoC chạy qua mọi tập một phần tử rồi ghép các log-prob theo thứ tự vị trí. Vector này khớp với vector PKL đầy đủ. Cả hai đối chiếu có sai lệch tuyệt đối tối đa **`0.000e+00`**. [Mã kiểm chứng](../../poc/scripts/padre_poc.py#L624)
   - **PKL-T** (Eqs. 32–33) trên Transformer **2 tầng** cho gradient rò rỉ từ các vị trí $j \notin U_i$ bằng đúng **`0.000e+00`** (trong khi gradient từ ngữ cảnh hợp lệ $U_i$ bằng **`3.883e-02`**).

3. **Kiểm chứng Algorithm 1 và hàm mất mát Eq. 14 trên CPU:**
   - Chuẩn hóa advantage GRPO (Eq. 1) đạt mean **`0.000e+00`**, std **`1.000000`**; prompt perturbation $p_{\text{drop}}=0.15$ trên 10,000 token đạt tỷ lệ thực nghiệm **`0.1551`**.
   - Chạy thực tế 5 bước huấn luyện AdamW ($\beta_1=0.9, \beta_2=0.99$) cho cả 6 phương án (`d1`, `PKL`, `PKL+`, `PKL-MC`, `PKL-U`, `PKL-T`): tất cả đều cho loss hữu hạn, chuẩn cập nhật tham số dương ($\approx 0.0310$–$0.0322$), và $D_{\text{KL}}$ tăng hợp lý từ `0.00e+00` tại bước 0 lên `7.239e-04`–`1.889e-03` tại bước 4 (`13.70`–`36.16 ms/step` trên CPU).

**Giới hạn của PKL-MC trong PoC.** Nhánh PKL-MC hiện nhân log-xác suất với độ dài lời giải $L$ trước khi tính tỷ số. Nếu bỏ qua giới hạn log-tỷ số, phép nhân này biến tỷ số $\rho$ thành $\rho^L$ và có thể làm thay đổi lúc clipping có tác dụng trong loss. Kết quả 5 bước xác nhận nhánh này chạy được và cập nhật được tham số trên mô hình nhỏ. Phép đối chiếu Monte Carlo ở mục 1 kiểm tra riêng gradient Eq. 20 trên bài toán rời rạc. Nhóm sẽ rà lại cách tính loss PKL-MC khi triển khai GĐ2 theo [Master Design](06_MASTER_DESIGN.md#4-pipeline-huấn-luyện). [Nhánh PKL-MC trong mã PoC](../../poc/scripts/padre_poc.py#L842)

---

## Tài liệu tham khảo (trích dẫn trong bài báo PADRE)

- Austin, J., Johnson, D. D., Ho, J., Tarlow, D., & Van Den Berg, R. (2021a). *Structured denoising diffusion models in discrete state-spaces*. NeurIPS, 34, 17981–17993.
- Austin, J., et al. (2021b). *Program synthesis with large language models*. arXiv:2108.07732.
- Besag, J. (1975). *Statistical analysis of non-lattice data*. Journal of the Royal Statistical Society Series D: The Statistician, 24(3), 179–195.
- Besag, J. (2001). *[Conditionally specified distributions: An introduction]: Comment*. Statistical Science, 16(3), 265–267.
- Chen, M. (2021). *Evaluating large language models trained on code*. arXiv:2107.03374.
- Choshen, L., Fox, L., Aizenbud, Z., & Abend, O. (2019). *On the weaknesses of reinforcement learning for neural machine translation*. arXiv:1907.01752.
- Clifford, P., & Hammersley, J. M. (1971). *Markov fields on finite graphs and lattices*.
- Cobbe, K., et al. (2021). *Training verifiers to solve math word problems*. arXiv:2110.14168.
- Guo, D., et al. (2025). *DeepSeek-R1: Incentivizing reasoning capability in LLMs via reinforcement learning*. arXiv:2501.12948.
- Hendrycks, D., et al. (2021). *Measuring mathematical problem solving with the MATH dataset*. arXiv:2103.03874.
- Hoogeboom, E., Gritsenko, A. A., Bastings, J., Poole, B., van den Berg, R., & Salimans, T. (2021). *Autoregressive diffusion models*. arXiv:2110.02037.
- Jaynes, E. T. (1979). *Concentration of distributions at entropy maxima*. ET Jaynes: Papers on probability, statistics and statistical physics, 315.
- Khalifa, M., Elsahar, H., & Dymetman, M. (2020). *A distributional approach to controlled text generation*. arXiv:2012.11635.
- Korbak, T., Elsahar, H., Kruszewski, G., & Dymetman, M. (2022). *On reinforcement learning and distribution matching for fine-tuning language models with no catastrophic forgetting*. NeurIPS, 35, 16203–16220.
- Lightman, H., et al. (2023). *Let's verify step by step*. arXiv:2305.20050.
- Luong, T. Q., Zhang, X., Jie, Z., Sun, P., Jin, X., & Li, H. (2024). *ReFT: Reasoning with reinforced fine-tuning*. arXiv:2401.08967.
- Neu, G., Jonsson, A., & Gómez, V. (2017). *A unified view of entropy-regularized Markov decision processes*. arXiv:1705.07798.
- Nie, S., et al. (2025). *Large language diffusion models*. arXiv:2502.09992.
- Nota, C., & Thomas, P. S. (2019). *Is the policy gradient a gradient?* arXiv:1906.07073.
- Ouyang, L., et al. (2022). *Training language models to follow instructions with human feedback*. NeurIPS, 35, 27730–27744.
- Paulus, R., Xiong, C., & Socher, R. (2017). *A deep reinforced model for abstractive summarization*. arXiv:1705.04304.
- Sahoo, S. S., et al. (2024). *Simple and effective masked diffusion language models*. NeurIPS.
- Schulman, J., Levine, S., Moritz, P., Jordan, M. I., & Abbeel, P. (2017a). *Trust region policy optimization*. arXiv:1502.05477.
- Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017b). *Proximal policy optimization algorithms*. arXiv:1707.06347.
- **Shankar, S. (2026). *PADRE: Pseudo-Likelihood Training for Reasoning Diffusion Language Models*. EACL 2026, 5514–5529.**
- Shao, Z., et al. (2024). *DeepSeekMath: Pushing the limits of mathematical reasoning in open language models*. arXiv:2402.03300.
- Shi, J., Han, K., Wang, Z., Doucet, A., & Titsias, M. (2024). *Simplified and generalized masked diffusion for discrete data*. NeurIPS, 37, 103131–103167.
- Sutton, R. S., & Barto, A. G. (1998). *Reinforcement Learning: An Introduction*. MIT Press.
- Sutton, R. S., McAllester, D., Singh, S., & Mansour, Y. (1999). *Policy gradient methods for reinforcement learning with function approximation*. NeurIPS, 12.
- Tang, X., Dolga, R., Yoon, S., & Bogunovic, I. (2025). *wd1: Weighted policy optimization for reasoning in diffusion language models*. arXiv:2507.08838.
- Wang, H., et al. (2024a). *Arithmetic control of LLMs for diverse user preferences: Directional preference alignment with multi-objective rewards*. arXiv:2402.18571.
- Williams, R. J. (1992). *Simple statistical gradient-following algorithms for connectionist reinforcement learning*. Machine Learning, 8, 229–256.
- Williams, R. J., & Peng, J. (1990). *An efficient gradient-based algorithm for on-line training of recurrent network trajectories*. Neural Computation, 2(4), 490–501.
- Ye, J., et al. (2025). *Dream 7B*.
- Zhao, S., Gupta, D., Zheng, Q., & Grover, A. (2025). *d1: Scaling reasoning in diffusion large language models via reinforcement learning*. arXiv:2504.12216.
- Zhu, F., et al. (2025). *LLaDA 1.5: Variance-reduced preference optimization for large language diffusion models*. arXiv:2505.19223.
- Ziebart, B. D. (2010). *Modeling Purposeful Adaptive Behavior with the Principle of Maximum Causal Entropy*. Ph.D. thesis, CMU.
- Ziebart, B. D., Maas, A. L., Bagnell, J. A., & Dey, A. K. (2008). *Maximum entropy inverse reinforcement learning*. AAAI.
