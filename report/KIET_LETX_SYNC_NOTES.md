# Ghi chú đồng bộ LetX cho 3 phần của Kiệt (GĐ3)

**Nhánh local hiện tại:** `kiet/docs/phase3-acl-sections` (tách từ `origin/main` @ `8bf43e7`)  
**Các file đã soạn sẵn (chưa push lên GitHub, chưa dán lên LetX):**
- `report/05_setup.tex` → **Section 5: Experimental Setup** (~0,40 trang)
- `report/06_results.tex` → **Section 6: Results and Analysis** (~0,90 trang, gồm 4 bảng single-column `[t]`, KHÔNG dùng `\resizebox`, KHÔNG dùng `table*`)
- `report/appendix_b.tex` → **Appendix B: Prompt, Parser Rules, and Qualitative Error Examples** (~1,0 trang)

> **Lưu ý khi dán lên LetX:** theo tin nhắn của Phước, hãy **xóa sạch nội dung khung AI cũ** trong 3 file tương ứng trên LetX trước khi dán bản mới.

---

## 1. Các placeholder `\cite{...}` cần khớp với `references.bib` trên LetX

| Key placeholder đang dùng | Nguồn tương ứng | File xuất hiện |
|---|---|---|
| `\cite{nie2025llada}` | LLaDA-8B-Instruct (Nie et al., 2025) | `05_setup.tex` |
| `\cite{dettmers2023qlora}` | QLoRA / NF4 4-bit (Dettmers et al., 2023) | `05_setup.tex` |
| `\cite{hu2022lora}` | LoRA (Hu et al., 2022) | `05_setup.tex` |
| `\cite{cobbe2021gsm8k}` | GSM8K (Cobbe et al., 2021) | `05_setup.tex` |
| `\cite{zhao2025d1}` | d1 / diffu-GRPO (Zhao et al., 2025) | `05_setup.tex` |
| `\cite{shankar2026padre}` | PADRE / PKL (Shankar, EACL 2026) | `05_setup.tex`, `06_results.tex` |
| `\cite{hllj_vigsm8k}` | `hllj/vi_gsm8k` (Hugging Face dataset, commit `ea730732`) | `05_setup.tex` |

> **Nhắc kiểm tra trích dẫn thư viện (Google Docs GĐ3 §3):** khi khớp với `references.bib` của Phong, nhớ xác nhận có cite riêng cho **`PEFT`** và **`bitsandbytes`** chưa (hiện `05_setup.tex` đang cite `hu2022lora` và `dettmers2023qlora`).

## 2. Các `\label{...}` và `\ref{...}` cần khớp với Phong & Thi

- **Do Kiệt định nghĩa:** `\label{sec:setup}`, `\label{sec:results}`, `\label{tab:en_main}`, `\label{tab:en_paired}`, `\label{tab:train_cost}`, `\label{tab:vi_transfer}`, `\label{app:prompt_parser_errors}`, `\label{tab:app_en_examples}`, `\label{tab:app_vi_examples}`
- **Cần khớp với Thi (`Appendix A`):** `\ref{app:hyperparams}` trong `05_setup.tex` → sửa theo đúng `\label` trong file Appendix A của Thi.

## 3. Package LaTeX tối thiểu cần có trong `main.tex`

- `amsmath` (có sẵn trong hầu hết template ACL)
- `booktabs` (`\toprule`, `\midrule`, `\bottomrule`)
- `tabularx` (dùng trong `appendix_b.tex` — thay cho `\resizebox`)
- `amssymb` (cho `\checkmark` trong `appendix_b.tex`)

## 4. Cảnh báo dấu tiếng Việt trong `appendix_b.tex` (`[VI-DIACRITICS CHECK]`)

Chỉ **3 dòng** trong `appendix_b.tex` chứa ký tự tiếng Việt có dấu (trong bảng `tab:app_vi_examples`):
- `main/test/228`: `"giờ."`, `"ột nửa"`
- `main/test/262`: `"viên bi bi bi bi"`
- `main/test/120`: `"tuần/tháng"`, `"Tììm"`, `"tổng sốống"`

*(Cả `05_setup.tex` và `06_results.tex` đều **100% ASCII / tiếng Anh**, không có dấu tiếng Việt.)*

**Cách xử lý tùy theo compiler trên LetX (`main.tex`):**
- **Nếu dùng `XeLaTeX` / `LuaLaTeX`** (có font Unicode hỗ trợ tiếng Việt): compile thẳng, không cần sửa.
- **Nếu dùng `pdfLaTeX` mặc định của ACL (`[T1]{fontenc}`):** sẽ lỗi Unicode → cần một trong hai cách:
  1. Thêm `\usepackage[T5,T1]{fontenc}` (nếu LetX có gói `vntex`) và bọc chữ tiếng Việt bằng `{\fontencoding{T5}\selectfont ...}`.
  2. Hoặc giữ bản tiếng Anh / chuyển tự ASCII kèm chú thích nghĩa tiếng Anh (ví dụ `\textit{gio.}`, `\textit{ot nua}`, `\textit{vien bi bi bi bi}`, `\textit{tuan/thang}`, `\textit{Tiim}`, `\textit{tong soong}`) nếu template khóa cứng `T1`.

## 5. Kiểm tra `table*` và dung lượng trang

- `06_results.tex` dùng **4 bảng single-column `table[t]`** → bám sát văn bản, giảm tối đa nguy cơ float nhảy làm đẩy `Sec. 9` sang Trang 5.
- `appendix_b.tex` dùng **2 bảng `table*[t]`** (đã ở Appendix nên không ảnh hưởng giới hạn 4 trang nội dung chính). Nếu tổng trang vượt ~7 trang hoặc Appendix B tràn quá 1 trang, có thể rút gọn mô tả cột `Observed Error / Fix Mechanism` hoặc chuyển `tab:app_en_examples` sang `tabular` compact hơn — **không sửa font/lề/spacing của `acl.sty`**.

## 6. Môi trường biên dịch local

- Đã kiểm tra trên máy hiện tại: **không có** `pdflatex`, `xelatex`, `lualatex`, `bibtex`, hay `latexmk`. Do đó việc compile PDF thật sẽ thực hiện trên **LetX** (tối ưu còn 1–2 lượt compile sau khi đã khớp `main.tex` & `references.bib`).
