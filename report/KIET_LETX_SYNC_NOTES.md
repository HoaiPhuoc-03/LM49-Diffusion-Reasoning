# Hướng dẫn đồng bộ LetX (đã kiểm chứng với `LM49_ACL_Short_Paper.zip`)

**Nhánh local:** `kiet/docs/phase3-acl-sections` (tách từ `origin/main` @ `8bf43e7`)  
**3 file đã sẵn sàng copy-paste 100% lên LetX** *(không cần sửa `main.tex`, không cần `tabularx`, 100% pure ASCII — an toàn tuyệt đối với `pdfLaTeX [T1]{fontenc}`)*:

| File local trong repo | File đích trên LetX | Lưu ý quan trọng |
|---|---|---|
| `report/05_setup.tex` | `sections/05_setup.tex` | **Xóa hết nội dung cũ** rồi dán đè |
| `report/06_results.tex` | `sections/06_results.tex` | **Xóa hết nội dung cũ** rồi dán đè |
| `report/appendix.tex` | `sections/appendix.tex` | **ĐÃ giữ nguyên `\input{sections/appendix_a}` ở dòng 1** (không mất Appendix A của Thi!) — xóa hết nội dung cũ rồi dán đè |

> **KHÔNG đụng vào:** `main.tex`, `acl.sty`, `acl_natbib.bst`, `sections/appendix_a.tex`, hoặc các file section của Thi, Phong, Phước.

---

## 1. Mục duy nhất cần thêm vào `custom.bib`

Tất cả 9 key khác đều **đã có sẵn** trong `custom.bib` (`nie2025llada`, `cobbe2021gsm8k`, `zhao2025d1`, `shankar2026padre`, `dettmers2023qlora`, `hu2022lora`, `mangrulkar2022peft`, `wilson1927probable`, `mcnemar1947note`). **Chỉ thiếu đúng 1 entry `hllj_vigsm8k`** — gửi Phong (phụ trách References) hoặc dán thêm vào cuối `custom.bib`:

```bibtex
@misc{hllj_vigsm8k,
  title        = {{vi\_gsm8k}: Vietnamese Translation of {GSM8K}},
  author       = {{hllj}},
  howpublished = {\url{https://huggingface.co/datasets/hllj/vi_gsm8k}},
  note         = {Commit \texttt{ea73073230d47321ee7f3b7e54934b827e13237a}, MIT license; verify commit year on Hugging Face}
}
```

## 2. Xác minh chéo với toàn bộ dự án LetX

- **`main.tex` compiler & packages:** dùng `pdfLaTeX` + `[T1]{fontenc}` + `[utf8]{inputenc}`, có `booktabs`, `amsmath`, `amssymb` nhưng **KHÔNG có `tabularx`**. Cả 3 file của Kiệt đã bỏ `tabularx` (dùng `p{...}` chuẩn) và chuyển 3 cụm tiếng Việt ngắn trong `tab:app_vi_examples` sang ASCII kèm nghĩa tiếng Anh → **0 lỗi Unicode, 0 lỗi package**.
- **`\ref` / `\label`:** `\ref{app:hyperparams}` khớp đúng dòng 3 của `sections/appendix_a.tex`. Không file nào khác trong dự án bị gãy `\ref` (chỉ file `06_results.tex` cũ từng gọi `app:errors` và `tab:main_results`).
- **Trích dẫn `PEFT` và `bitsandbytes`:** `PEFT` đã cite `\citep{mangrulkar2022peft}` ở `05_setup.tex` (và Thi cũng cite ở `appendix_a.tex`); `bitsandbytes` được cả Kiệt và Thi cite qua `\citep{dettmers2023qlora}`.
- **Lệnh kiểm tra cuối sau khi dán lên LetX:** chỉ bấm **Recompile 1 lần** và kiểm tra:
  1. `0` lỗi LaTeX, `0` citation `?`, `0` ref `??`.
  2. `0` `Overfull \hbox` ở 6 bảng (`tab:en_main`, `tab:en_paired`, `tab:train_cost`, `tab:vi_transfer`, `tab:app_en_examples`, `tab:app_vi_examples`).
  3. **Mục 1–9 nằm gọn ≤ 4 trang** (Trang 1–4); `References` bắt đầu Trang 5; `Appendix A & B` gọn Trang 6–7 (< 10 trang tổng).
