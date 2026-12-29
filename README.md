# VN Traffic Law Benchmark

Thực nghiệm Zero-shot, không cung cấp ngày đăng (ZS-NoDate), theo cấu trúc IRAC trên 1.763 câu hỏi pháp luật giao thông Việt Nam.

## Chạy trên Google Colab

1. Mở một notebook trong `notebooks/zs_nodate_irac_v1/` từ GitHub và chọn GPU phù hợp với mô hình (cấu hình dùng BF16, một số mô hình dùng NF4 4-bit).
2. Nếu mô hình yêu cầu quyền truy cập Hugging Face, thêm secret `HF_TOKEN` trong Colab.
3. Chạy lần lượt các cell. Notebook clone repository GitHub trong runtime Colab khi chưa có checkout, sau đó đọc hai CSV trong `data/` và nạp mô hình từ Hugging Face.
4. Kết quả được lưu dưới `outputs_zs_nodate_irac/` trong repository cục bộ. Tải file JSONL về máy trước khi kết thúc runtime nếu cần dùng lại.

Chọn `RUN_MODE` trong notebook hoặc dùng mặc định từ `shared_config.py`:

| Mode | Số câu |
|---|---:|
| `smoke_12` | 12 |
| `cal_100` | 100 |
| `full` | 1.763 |

Inference tiếp tục từ các mã đã lưu nếu file JSONL còn tồn tại trong runtime. Cấu hình và prompt dùng chung được đặt trong `shared_config.py`.

## Đánh giá

Mở `04_llm_judge/02_eval_temporal_judge_2tier.ipynb`, chọn `MODEL_TAG` và `RUN_MODE` tương ứng kết quả inference. Nếu dùng runtime khác, tải file JSONL lên Colab rồi điền đường dẫn vào `PRED_FILE`. Kết quả chấm lưu tại `judged_zs_nodate_irac/`.
