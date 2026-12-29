# VN Traffic Law Benchmark

Thực nghiệm **ZeroShot-IRAC** trên 1.763 câu hỏi pháp luật giao thông Việt Nam. Mô hình trả lời theo cấu trúc IRAC, không sử dụng RAG và không được cung cấp ngày đăng.

## Quy trình thực nghiệm

```mermaid
flowchart LR
    A[CSV từ GitHub] --> B[Chọn tập câu hỏi]
    B --> C[14 mô hình ZeroShot-IRAC]
    C --> D[Kết quả JSONL]
    D --> E[Đối chiếu quy tắc]
    E --> F[Giám khảo Qwen3-32B]
    F --> G[Kết quả đánh giá JSONL]
```

Hai sơ đồ PNG trong `docs/` là tài liệu thiết kế ban đầu.

## Chạy trên Google Colab

1. Mở một notebook trong `notebooks/zeroshot_irac_v1/` từ GitHub và chọn GPU phù hợp với mô hình (cấu hình dùng BF16, một số mô hình dùng NF4 4-bit).
2. Nếu mô hình yêu cầu quyền truy cập Hugging Face, thêm secret `HF_TOKEN` trong Colab.
3. Chạy lần lượt các cell. Notebook clone repository GitHub trong runtime Colab khi chưa có checkout, sau đó đọc hai CSV trong `data/` và nạp mô hình từ Hugging Face.
4. Kết quả được lưu dưới `outputs_zeroshot_irac/` trong repository cục bộ. Tải file JSONL về máy trước khi kết thúc runtime nếu cần dùng lại.

Chọn `RUN_MODE` trong notebook hoặc dùng mặc định từ `shared_config.py`:

| Chế độ | Số câu |
|---|---:|
| `smoke_12` | 12 |
| `cal_100` | 100 |
| `full` | 1.763 |

Inference tiếp tục từ các mã đã lưu nếu file JSONL còn tồn tại trong runtime. Cấu hình và prompt dùng chung được đặt trong `shared_config.py`.

## Đánh giá

Mở `04_llm_judge/02_eval_temporal_judge_2tier.ipynb`, chọn `MODEL_TAG` và `RUN_MODE` tương ứng kết quả inference. Nếu dùng runtime khác, tải file JSONL lên Colab rồi điền đường dẫn vào `PRED_FILE`. Kết quả chấm lưu tại `judged_zeroshot_irac/`.

Các file JSONL đã tạo trước khi đổi tên thiết lập vẫn có thể được chấm bằng `PRED_FILE`. Kết quả đánh giá mới lưu theo tên ZeroShot-IRAC và ghi nhận phiên bản cấu hình của dự đoán gốc.
