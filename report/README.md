# Báo cáo Cuối kỳ (`report/`)

Thư mục chứa mã nguồn LaTeX và tệp PDF xuất bản cho báo cáo đồ án cuối kỳ **LM49**.

## Quy chuẩn định dạng

- **Mẫu báo cáo**: Chính thức từ [acl-org/acl-style-files](https://github.com/acl-org/acl-style-files) (`acl.sty`, `acl_natbib.bst`, chế độ `\usepackage[final]{acl}`), không chỉnh sửa font, lề hay khoảng cách dòng.
- **Ngôn ngữ**: Tiếng Anh.
- **Độ dài**: Tối đa **4 trang nội dung chính** (Abstract và Mục 1–9); *References* và *Appendix* nằm ngoài giới hạn 4 trang.
- **Nguồn số liệu khóa**: Mọi bảng kết quả, kiểm định thống kê, chi phí GPU và ví dụ định tính được đồng bộ trực tiếp từ các script kiểm toán độc lập (`scripts/analyze_task_c.py`, `scripts/analyze_vi_transfer.py`) và kết quả lưu trên Google Drive.

## Biên dịch cục bộ (khi có TeX Live)

```bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```
