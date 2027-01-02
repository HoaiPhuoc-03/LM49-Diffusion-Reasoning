# Dữ liệu Thực nghiệm (LM49)

Thư mục quản lý tài liệu nguồn dữ liệu, mã kiểm chứng toàn vẹn SHA-256 và tập chia song ngữ tinh lọc gọn của đề tài **LM49**. Các tệp dữ liệu lớn từ `openai/gsm8k` không commit trực tiếp vào kho mã nguồn Git mà được đóng gói đầy đủ trong gói dữ liệu nén nộp cuối kỳ và có thể tái tạo chính xác bằng [`scripts/prepare_data.py`](../scripts/prepare_data.py).

## 1. Tập chính tiếng Anh (`openai/gsm8k`, cấu hình `main`)

Chuẩn bị từ nguồn chính thức [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) (loại 20 câu dev E3 khỏi tập train) bằng [`scripts/prepare_data.py`](../scripts/prepare_data.py), khớp các mã SHA-256 khóa sau:

- `train.jsonl` (7.453 mẫu) — SHA-256: `8c14a7cafa413a23f4abec8f29d2be0225218792b7b32c1a00502b20e9384496`
- `dev.jsonl` (20 mẫu E3) — SHA-256: `8d5c4a45696ca8b9fb7f3a9f87a9eee1d1192b3052001d1540813a6e634f0f70`
- `test.jsonl` (1.319 mẫu) — SHA-256: `2f49381fa533cbe07e321e40431def85636385133cc7284a9f8c2226b2747c2a`
- `test_200_seed42.jsonl` (200 mẫu kiểm thử chính, `seed = 42`) — SHA-256: `0420bfb8f1068b8d94e6e0e90781098098a8e7dff01d07a80259b68816945cff`

## 2. Tập mở rộng tiếng Việt Zero-Shot (`Vi-GSM8K-50`, từ `hllj/vi_gsm8k`)

Tập song ngữ do nhóm tự tinh lọc và kiểm duyệt thủ công, lưu trực tiếp trong [`data/splits/`](splits/):

- [`data/splits/vi_test_50_seed42.jsonl`](splits/vi_test_50_seed42.jsonl): 50 câu tiếng Việt ghép cặp 1–1 theo `source_index` với `test_200_seed42.jsonl` (đã lọc tự động 17 câu lệch số và kiểm duyệt thủ công loại 6 câu lỗi dịch máy) — Raw SHA-256: `714d632402683bfff8b020bf922e2f13ac3bf386dc325d42e438f4399ebc764d`.
- [`data/splits/vi_test_50_manifest.json`](splits/vi_test_50_manifest.json): đầy đủ nguồn commit `ea73073230d47321ee7f3b7e54934b827e13237a` từ [hllj/vi_gsm8k](https://huggingface.co/datasets/hllj/vi_gsm8k), danh sách loại mẫu và canonical SHA-256 `1b9434ef81fd8a56bcf93119d44f18dc1135f34770c2cb296e1c48743fddb37f`.
