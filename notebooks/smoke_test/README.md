# VNTLQA — Smoke test

Gói Colab độc lập tại `notebooks/smoke_test/`, dùng dataset V3 Final 1.699 câu và config chung của workspace.

## Chạy
1. Mở `00_check.ipynb` trong Colab và upload **`bundle.zip`** nằm cạnh notebook để kiểm tra dữ liệu.
2. Chọn notebook model tương ứng; chọn GPU và chạy lần lượt. Chỉ upload notebook và bundle, không cần upload cả workspace.
3. Mặc định `RUN_MODE="smoke_12"` và `EXPERIMENT="E1"`.
4. Với model gated, tạo Secret theo tên in ở đầu notebook, cho phép Notebook access. Các Secret vẫn như phiên bản trước; giá trị token không nằm trong folder.
5. Khi chốt thiết kế, dùng `calibration_dev` (50), `calibration_validation` (50), `calibration_100` (100), `test_1599` (1.599) hoặc `full` (1.699). Validation/100/test/full cần revision đã pin và CONFIRM_FROZEN=True. Full bao gồm calibration.
6. Mỗi người chạy một notebook model trên Drive của mình. Nếu chia cùng model, cùng `SHARD_COUNT`, mỗi tài khoản một `SHARD_ID` khác nhau (bắt đầu từ 0). Không chạy hai runtime đồng thời ghi cùng Drive/run.
7. Ví dụ `qwen3_4b_E1_smoke12_r01.zip`. Thêm `_reason` khi bật reasoning, `_s0of2` khi chia shard. Resume với cùng RUN_TAG/revision/config/bundle/môi trường. Đổi RUN_TAG khi cần lượt mới. Judge dùng model, mode, scope, RUN_TAG; đổi RUN_TAG khi thay danh sách prediction ZIP.
8. ZIP inference có `predictions.jsonl`, `predictions.csv`, `manifest.json`; ZIP Judge có `judgments.jsonl`, `judgments.csv`, `manifest.json`. Thống kê trong `manifest.summary`, CSV có trạng thái từng ID, JSONL giữ checkpoint. Đưa ZIP vào `results/incoming/` rồi chạy `python scripts/merge_results.py` từ root.

## Danh sách
- 00_check: kiểm tra dataset CPU.
- 01–13: từng model sinh đáp án, mỗi notebook một model.
- 90_judge_gptoss, 91_judge_aya: hai Judge độc lập.

## Gói runtime
`bundle.zip` chứa dataset, 4 tập CSV cố định, configs, src/vntlqa và requirements. Cập nhật bundle bằng `python scripts/prepare_colab_bundle.py` tại root. Notebook local dùng chính bundle đi kèm.

## Trạng thái kiểm tra
Kiểm tra cú pháp 16 notebook, bundle/hash, export, resume và merge bằng CPU test doubles. Chưa chạy inference GPU. Vistral-Legal (GGUF), PhoGPT (remote code) và Vietnam-Law-Llama3 vẫn cần smoke thực tế.
