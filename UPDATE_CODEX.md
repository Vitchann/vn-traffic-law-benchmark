# Cập nhật repository đang có

Đây là bản source hoàn chỉnh (không có .git, thư mục ngoài dự án, model weights hoặc raw results). **Chỉ đồng bộ phần evaluation**, không thay bản inference đang dùng trên Colab, không sửa dataset/split/prompt inference, không tạo lại inference bundle.

Nếu dùng Codex với repository hiện tại:
1. Giải nén ZIP vào thư mục tạm, KHÔNG tạo thêm một project lồng bên trong workspace.
2. So sánh và copy các file mới/đã sửa (danh sách phía dưới) về đúng đường dẫn tương đối của repo. Không xóa kết quả/Drive, không thay .git, không overwrite notebook inference đã chỉnh sau snapshot.
3. Di chuyển khỏi smoke_test hai notebook judge cũ 90_judge_gptoss.ipynb và 91_judge_aya.ipynb (nội dung v2 nằm trong notebooks/evaluation/). Nếu có chỉnh sửa cục bộ riêng, sao lưu trước khi loại bỏ. Không giữ judge v1 trong đường chạy v2.
4. Chạy test_evaluation_v2.py và test_pipeline.py. Kiểm tra trước commit: SHA inference bundle và dataset không đổi. Kiểm tra notebook evaluation bundle hash khớp. Commit phần evaluation và push repo khi đã xem diff.
5. Mở notebook evaluation từ GitHub sau khi push. GITHUB_REF mặc định main, bundle phải có SHA đúng theo notebook. Ghim SHA commit sau push nếu chạy chính thức.

Danh sách file cần đồng bộ:
- README.md, research_log.md, literature_review.md, UPDATE_CODEX.md, .gitignore
- configs/judge.json, configs/metrics.json, configs/rubric_v2.json
- requirements-evaluation.txt
- src/vntlqa/evaluation.py, src/vntlqa/automatic_metrics.py, src/vntlqa/judge.py, src/vntlqa/prediction_inputs.py
- scripts/evaluate_predictions.py, scripts/merge_results.py, scripts/analyze_pairs.py, scripts/test_pipeline.py, scripts/test_evaluation_v2.py, scripts/make_notebooks.py, scripts/prepare_evaluation_bundle.py, scripts/make_eval_notebooks.py, scripts/make_figures.py
- notebooks/evaluation/ (toàn bộ) và notebooks/smoke_test/README.md
- assets/03_evaluation_protocol.png, assets/03_evaluation_protocol.svg

Phạm vi chưa sửa: các lỗi GPU/dependency của generator đã được audit; bản PEFT Vietnam-Law-Llama3 chạy thành công cần đồng bộ source riêng. Không chạy lại inference chỉ vì rubric mới. BERTScore và Judge 0–4 cần kiểm chứng GPU thật; không dùng điểm mô phỏng làm kết quả paper.
