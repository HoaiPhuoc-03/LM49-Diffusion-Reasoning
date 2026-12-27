# Dữ liệu Thực nghiệm (LM49)

Kho lưu trữ dữ liệu dung lượng lớn nằm tại [Thư mục `datasets/` trên Google Drive của nhóm](https://drive.google.com/drive/folders/1h9rAQlM3ETKdSJKezGGg2GgnZyB2o9Px), tách biệt với các tệp chia tập gọn và manifest SHA-256 theo dõi trực tiếp trên GitHub.

## 1. Tập chính tiếng Anh (`openai/gsm8k`, cấu hình `main`)

Chuẩn bị bởi [`scripts/prepare_data.py`](../scripts/prepare_data.py) và lưu trên Drive tại `datasets/gsm8k-main-prepared/`:

- `train.jsonl` (7.453 mẫu, đã loại 20 câu dev E3) — SHA-256: `8c14a7cafa413a23f4abec8f29d2be0225218792b7b32c1a00502b20e9384496`
- `dev.jsonl` (20 mẫu E3) — SHA-256: `8d5c4a45696ca8b9fb7f3a9f87a9eee1d1192b3052001d1540813a6e634f0f70`
- `test.jsonl` (1.319 mẫu) — SHA-256: `2f49381fa533cbe07e321e40431def85636385133cc7284a9f8c2226b2747c2a`
- `test_200_seed42.jsonl` (200 mẫu đánh giá chính thức, `seed = 42`) — SHA-256: `0420bfb8f1068b8d94e6e0e90781098098a8e7dff01d07a80259b68816945cff`

## 2. Tập mở rộng tiếng Việt Zero-Shot (`Vi-GSM8K-50`, từ `hllj/vi_gsm8k`)

Lưu đồng thời trong kho mã nguồn tại [`data/splits/`](splits/) và trên Drive tại [`datasets/vi-gsm8k-50/`](https://drive.google.com/drive/folders/1yfCJiqdmXnWh--YSx4Xbh8RWqG5Tf41B):

- [`data/splits/vi_test_50_seed42.jsonl`](splits/vi_test_50_seed42.jsonl) (50 câu song ngữ ghép cặp 1–1 theo `source_index` với `test_200_seed42.jsonl`, đã lọc tự động 17 câu lệch số và kiểm duyệt thủ công loại 6 câu lỗi dịch máy) — Raw SHA-256: `714d632402683bfff8b020bf922e2f13ac3bf386dc325d42e438f4399ebc764d`
- [`data/splits/vi_test_50_manifest.json`](splits/vi_test_50_manifest.json) (đầy đủ nguồn commit `ea73073230d47321ee7f3b7e54934b827e13237a`, lý do loại từng mẫu, chuẩn hóa số học và canonical SHA-256 `1b9434ef81fd8a56bcf93119d44f18dc1135f34770c2cb296e1c48743fddb37f`).
