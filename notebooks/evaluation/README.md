# Evaluation v2

## Colab
1. Đưa thư mục này vào repo cùng source đã cập nhật, commit và push (không thêm token/results).
2. Mở từng notebook từ GitHub. GITHUB_REF="main" tải bundle đúng SHA256; sau khi push thay main bằng SHA commit 40 ký tự để pin. Nếu private thêm GH_TOKEN quyền đọc Contents. Không dùng inference bundle cũ để chấm v2.
3. Mặc định đọc prediction ZIP/folder trong MyDrive/VNTLQA_runs_v3; COHORT="smoke", EXPERIMENT="E1", SCOPE="silver". Muốn chọn đúng một lượt hoặc bỏ r01 lỗi, điền PREDICTION_PATHS gồm đường dẫn folder/ZIP/JSONL. Các signature không gộp. Manifest-only vẫn hiện Coverage=0. Model chưa có manifest không được tự giả định đã chạy.
4. Chạy 00_python_metrics (L4 nếu có GPU); BERTSCORE=True mặc định. 90_judge_gptoss và 91_judge_aya cần GPU đủ VRAM; Aya cần quyền truy cập HF; Secret theo registry, HF_TOKEN fallback. Mode plain chính, rule dành cho ablation; không tải hai model cùng runtime.
5. Outputs ở MyDrive/VNTLQA_eval, không sửa VNTLQA_runs_v3. Python: metrics.csv, summary.csv, manifest.json. Judge: judgments.jsonl, judgments.csv, manifest.json. Giữ tag khác nếu đổi input/config.
6. Smoke/dev tự resolve SHA BERTScore và judge, ghi manifest. Khi chốt, điền BERT_REVISION / REVISION, GITHUB_REF commit SHA và CONFIRM_FROZEN=True cho validation/test. COHORT dùng tên manifest (smoke, calibration_dev, calibration_validation, calibration_100, test, full, temporal*). Không dùng full để hiệu chỉnh.

## CLI
Tại repository root:
    python -m pip install -r requirements-evaluation.txt
    python scripts/evaluate_predictions.py --incoming results/incoming --output results/evaluation/python_smoke_r01 --cohort smoke --experiment E1
    python scripts/merge_results.py
    python scripts/analyze_pairs.py
    python scripts/test_evaluation.py
    python scripts/test_pipeline.py

Thêm --skip-bertscore chỉ kiểm tra Python cơ bản (không có điểm BERTScore). Đưa prediction và judge vào results/incoming trước khi merge.

summary.csv: chọn split=ALL cho toàn cohort, hoặc split riêng; không cộng các dòng ALL và split. Coverage = success/expected (bao gồm shard chưa nhận); answer_coverage là token recall, không phải semantic completeness. Thiếu/lỗi → null chất lượng; *_n là số điểm hợp lệ. Length-capped vẫn có điểm nếu status ok, cần báo riêng. BERTScore mBERT cased layer 9, giới hạn 512 token gồm special tokens, không cắt ngầm; quá dài status too_long. BLEU 0–100; overlap 0–1; BERTScore raw không rescale; Judge 0–4. Monetary so tập giá trị VND, không xác minh mức phạt. Không tạo điểm tổng tùy ý.

Phiếu human_scores_template.csv ghi score_max=4. Nếu thư mục đã có phiếu 0–2 trùng tên, script tạo human_scores_template_kpcr.csv. Rubric 1.0 vẫn merge riêng, không quy đổi. P null trên silver.

## Cập nhật bundle

    python scripts/prepare_evaluation_bundle.py
    python scripts/make_eval_notebooks.py

Hai lệnh tạo `vntlqa-eval.zip` và đồng bộ hash vào ba notebook evaluation. Bundle inference pin cũ giữ nguyên. Commit/push bundle mới; notebook kiểm tra hash. Nếu pin HF revision trong config, chạy lại hai lệnh trước khi push.
