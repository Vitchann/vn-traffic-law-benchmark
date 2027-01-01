# VNTLQA — Smoke test

Gói Colab độc lập tại `notebooks/smoke_test/`, dùng dataset V3 Final 1.699 câu và config chung của workspace.

## Chạy
1. Mở `00_check.ipynb` trong Colab để kiểm tra dataset trên CPU. Notebook tự tải `vntlqa-colab-bundle.zip` từ GitHub.
2. Chọn notebook model tương ứng và GPU. Nếu repository private, thêm `GH_TOKEN` có quyền đọc Contents vào Colab Secrets và bật Notebook access. Drive lưu kết quả và checkpoint.
3. Mặc định `RUN_MODE="smoke_12"`, `EXPERIMENT="E1"`, `RUN_TAG="r01"`.
4. Với model gated, tạo Secret theo tên in ở đầu notebook, cho phép Notebook access. Các Secret vẫn như phiên bản trước; giá trị token không nằm trong folder.
5. Khi chốt thiết kế, dùng `calibration_dev` (50), `calibration_validation` (50), `calibration_100` (100), `test_1599` (1.599) hoặc `full` (1.699). Validation/100/test/full cần revision đã pin và CONFIRM_FROZEN=True. Full bao gồm calibration.
6. Mỗi người chạy một notebook model trên Drive của mình. Nếu chia cùng model, cùng `SHARD_COUNT`, mỗi tài khoản một `SHARD_ID` khác nhau (bắt đầu từ 0). Không chạy hai runtime đồng thời ghi cùng Drive/run.
7. Ví dụ thư mục `MyDrive/VNTLQA_runs_v3/qwen3_4b_E1_smoke12_r01`. Thêm `_reason` khi bật reasoning, `_s0of2` khi chia shard. Resume với cùng RUN_TAG/revision/config/bundle/môi trường. Chấm điểm bằng bộ v2 ở ../evaluation; dùng `PREDICTION_PATHS` để chỉ định các đường dẫn kết quả.
8. Mỗi run inference có `predictions.jsonl`, `predictions.csv`, `manifest.json`; mỗi run Judge có `judgments.jsonl`, `judgments.csv`, `manifest.json`. Thống kê trong `manifest.summary`, CSV có trạng thái từng ID, JSONL giữ checkpoint. Đưa từng thư mục kết quả vào `results/incoming/` rồi chạy `python scripts/merge_results.py` từ root.

## Danh sách
- 00_check: kiểm tra dataset CPU.
- 01–13: từng model sinh đáp án, mỗi notebook một model.
- Ba notebook đánh giá chuyển sang [../evaluation](../evaluation), dùng bundle riêng.

## Gói runtime
`vntlqa-colab-bundle.zip` chứa dataset, 4 tập CSV cố định, configs, src/vntlqa và requirements. Commit cố định `b5ef854e1af5d7ad8d2cf2ae8d7ef410de97cc7e`, SHA256 `7f49ed4b7ab34a95ff03e7239c180cc081a596db16587c751d07d9c0afa08501`. Khi cần cập nhật, chạy `python scripts/prepare_colab_bundle.py`, commit và push bundle, cập nhật hai SHA trong `scripts/make_notebooks.py` rồi chạy script.

## Trạng thái kiểm tra
Kiểm tra cú pháp 14 notebook inference/check, bundle/hash, export, resume và merge bằng CPU test doubles. Chưa chạy inference GPU. Vistral-Legal (GGUF), PhoGPT (remote code) và Vietnam-Law-Llama3 vẫn cần smoke thực tế.
