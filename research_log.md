# Research Log — VNTLQA

Nhật ký là bằng chứng tái lập thực nghiệm. Không điền số liệu dự đoán như kết quả đã chạy. Git commit, SHA256, model revision và run manifest phải khớp.

## 2026-12-31 — Đóng băng dữ liệu và chuẩn bị workspace

| Hạng mục | Trạng thái / quyết định |
|---|---|
| Nguồn dữ liệu | vn_traffic_law_qa_v3_final.csv, 1.699 bản ghi sau đợt loại 61 câu chưa giải quyết được căn cứ |
| Tên mới | dataset/vntlqa.csv; giữ từng byte |
| Dataset SHA256 | 5f554c46528c59cfdfe2209cbb30d1f09bad9204549de97abfc5254b17515d50 |
| Metadata | Tạo lại theo Mã; 50 dev, 50 validation, 1.599 test; 12 smoke trong dev; 200 temporal candidate + 50 reserve thuộc test |
| Gold temporal | 0 mẫu approved; phiếu review 350 ứng viên pending; không dùng ngày đăng làm mốc mặc định |
| Paper | RQ1 tổng quát, RQ2 IRAC, RQ3 temporal/oracle evidence, RQ4 judge hiệu chuẩn |
| Models | 8 primary checkpoint, reasoning bổ sung, 2 độc lập judge; cần pin revision |
| Code | Chuẩn bị configs, adapters, notebooks, checkpoint, ZIP nhập/xuất, merge, biểu đồ |
| Kiểm tra code | Compile mọi cell notebook; test pipeline CPU bằng test doubles: 24 lượt prediction mô phỏng, 48 lượt judge mô phỏng, resume, ZIP, merge và paired analysis; không lưu kết quả mô phỏng trong workspace |
| Run thật | Chưa chạy inference hay judge trên GPU; không có điểm benchmark mới |

### Việc cần làm tiếp

- [ ] Hai thành viên mở cùng workspace, dùng cùng archive và config đã pin.
- [ ] Smoke 12 câu trên từng model E1/E2; kiểm tra template, khả năng tiếng Việt, context, thời gian, lỗi, GPU.
- [ ] Ghi revision, runtime versions, seed, các vấn đề, thống nhất sửa config.
- [ ] Rà temporal cho dev/validation và test candidate; ghi xác minh, người rà và phân xử.
- [ ] Chọn tập mẫu chấm người cân bằng model/điều kiện, đóng băng danh sách; chạy judge plain/rule trên dev.
- [ ] Chốt rubric/prompt; kiểm tra trên calibration validation, lưu agreement và mẫu lỗi.
- [ ] Chạy E1/E2 test; chạy E3/E4 trên subset gold. Không chỉnh prompt dựa test.
- [ ] Merge ZIP, kiểm kê coverage và lỗi; viết kết quả, CI, hạn chế, không giả định ground truth toàn bộ.

## Mẫu nhật ký cho mỗi đợt chạy

| Trường | Giá trị điền sau |
|---|---|
| Ngày/Người chạy | |
| Mục tiêu / RQ / experiment | |
| Run name / Git commit | |
| Dataset + metadata + temporal hash | |
| Model ID / revision | |
| GPU / package versions | |
| Config / prompt hash / seed / shard | |
| Cohort, planned, success, missing | |
| Thời gian, input/output tokens | |
| Lỗi (IDs) và việc xử lý | |
| ZIP kết quả / SHA256 | |
| Thay đổi, lý do và đối tượng bị ảnh hưởng | |
| Quyết định có được dùng test hay không | |

## Mẫu ghi lỗi và thay đổi phương pháp

| Date | Stage | ID | Observation | Evidence / output path | Resolution / impact |
|---|---|---|---|---|---|
| | | | | | |

## Mẫu chia job

| Owner | Model | Experiment | Cohort | Shard | Run name | Status | ZIP / SHA256 |
|---|---|---|---|---|---|---|---|
| | | | | | | | |

Các mẫu trống là để team điền, không phải là kết quả.

## 2026-12-31 — Tách notebook theo model và hỗ trợ Colab nhiều tài khoản
- Panel đã cập nhật thành 13 generator, 2 judge; checkpoint cũ không chọn được giữ registry optional.
- Giữ nguyên byte/hash v3 final và metadata. Xuất 4 CSV cohort cố định, không tái phân tập.
- Mỗi notebook có Secret riêng, RUN_MODE, experiment, owner, shard, revision, run tag; export CSV/JSONL/manifest/ZIP và coverage.
- Base CPT: completion (512 token; context bảo thủ). LawVinaLlama 1.024 token và 2.048 context bảo thủ. PhoGPT tải BF16/FP16, legacy custom code. Vistral-Legal native Q4_K_M (GGUF / llama.cpp GPU). R1 dùng reasoning 4.096 token. Không coi các ngoại lệ là môi trường đồng nhất.
- Kiểm tra model card: xác định repo 5 Legal/Base, GGUF filename và hash, Vietnam-Law-Llama3 không xác minh được tree/weights độc lập; có gate kiểm tra repository trước chạy, không tự fallback.
- Kiểm thử CPU bằng test double: 13 x 12 dòng smoke giả lập trong thư mục tạm, 16 notebook compile, partition/shards, prompt isolation, temporal gate, checkpoint, judge, merge, export. Không phải inference thật. Chưa có GPU test, chưa có điểm benchmark.
- Chủ động tách signature theo cohort để không trộn các mẫu lặp giữa smoke/calibration/full. Khi phân tích chỉ sử dụng run/cohort đã đăng ký và tập test độc lập.

## 2026-12-31 — Tích hợp VNTLQA_workspace_v3_colab.zip vào repository

- Tích hợp trên `main` từ commit `b996982`. Thay sáu notebook điều phối cũ bằng 13 notebook inference theo model và hai notebook judge, cập nhật notebook 00, registry, adapters, script xuất split/kết quả, merge, phân tích và tài liệu. Tái sử dụng các file cấu hình và module không thay đổi. Các file cũ được sao lưu ngoài repository. Không thay đổi `results/` hoặc phiếu rà soát temporal.
- Dataset V3 Final trước và sau tích hợp đều có 1.699 ID duy nhất, SHA256 `5f554c46528c59cfdfe2209cbb30d1f09bad9204549de97abfc5254b17515d50`. Metadata và audit giữ nguyên, khớp `dataset/split_manifest.json`. Bốn CSV split có lần lượt 12, 100, 1.699 và 1.599 câu, đúng ID, nguyên văn câu hỏi và hash trong `dataset/splits/manifest.json`.
- Phát hiện cấu hình `core.autocrlf` trên Windows có thể chuẩn hóa xuống dòng của các CSV split mới. Bổ sung `dataset/splits/*.csv -text` trong `.gitattributes` để giữ nguyên byte và checksum qua Git. Không có xung đột dữ liệu hay thay đổi chưa commit trước tích hợp.
- Bundle Colab tại root giữ nguyên byte như bản ZIP cấp, SHA256 `c16971dee4293e60df4fd3adc58a7915be94b38ca4b962b121d5c8a3b4796d23`. Đã kiểm tra 26 thành phần trong bundle khớp workspace. Giữ quy tắc `.gitignore` cho ZIP sinh ra từ `scripts/prepare_colab_bundle.py`.
- Kiểm thử CPU `scripts/test_pipeline.py` PASS: phân tập và prompt isolation, temporal gate, resume, merge, paired analysis, 156 prediction smoke mô phỏng trên 13 generator, 24 prediction E1/E2 và 48 judgment mô phỏng trong bài kiểm thử bổ sung. Compile 16/16 notebook; chạy setup/kiểm tra cohort trên bundle giải nén tạm, tái tạo notebook và bốn split, đối chiếu kết quả thành công. Hai lần chạy kiểm tra bổ sung bị gián đoạn do bộ lọc cell của công cụ kiểm tra và encoding console Windows, đã chỉnh cách kiểm tra và chạy lại thành công.
- Không tải trọng số, không chạy model thật, không gọi API trả phí. Chưa có kết quả benchmark GPU. Các candidate checkpoint và adapter vẫn cần kiểm tra thực tế trong giai đoạn smoke Colab.
- Xác minh bản checkout từ Git index trong thư mục tạm: dataset, metadata, audit, temporal và bốn CSV split giữ nguyên byte. Quét mẫu credential trên toàn bộ file staged và nội dung bundle không phát hiện token thực hay file môi trường; các tên Secret trong registry chỉ là định danh biến.

## 2027-01-01 — Smoke test Colab

- Tích hợp `colab_v3.zip` vào `notebooks/smoke_test/` (16 notebook, gồm 13 inference, 2 Judge, 1 kiểm tra dataset), giữ model, Secret HF_TOKEN, prompt và thông số inference. Bộ notebook v3 cũ và `results/` giữ nguyên.
- Tên ZIP rút gọn, ví dụ `qwen3_4b_E1_smoke12_r01.zip`; thêm hậu tố reasoning/shard khi cần. Export inference/Judge chỉ có JSONL, CSV và manifest; `manifest.summary` chứa thống kê, CSV có cả trạng thái missing, JSONL giữ lịch sử checkpoint.
- Tạo lại `notebooks/smoke_test/bundle.zip` từ workspace, SHA256 `7f49ed4b7ab34a95ff03e7239c180cc081a596db16587c751d07d9c0afa08501`. Dataset 1.699 câu giữ SHA256 `5f554c46528c59cfdfe2209cbb30d1f09bad9204549de97abfc5254b17515d50`.
- CPU PASS: compile notebook, tìm bundle từ ba thư mục, export đúng 3 file, resume run dở, retry lỗi, 13 generator mô phỏng, hai Judge, merge 24 prediction/48 judgment và phân tích cặp. Không tải model, không chạy GPU. Không có xung đột config/dữ liệu.

## 2027-01-01 — Tự tải bundle Colab từ GitHub theo commit cố định

- Khóa cả 16 notebook vào commit `b5ef854e1af5d7ad8d2cf2ae8d7ef410de97cc7e`, file `notebooks/smoke_test/vntlqa-colab-bundle.zip`, SHA256 `7f49ed4b7ab34a95ff03e7239c180cc081a596db16587c751d07d9c0afa08501`. Tải tự động, xác minh hash, giải nén vào runtime; repository private dùng `GH_TOKEN` từ Colab Secrets. Drive lưu results/checkpoint.
- Giữ nguyên dataset, prompts, model registry, cấu hình và HF Secrets. Mặc định smoke_12/E1/r01; Judge tìm prediction tương ứng trên Drive hoặc dùng đường dẫn chỉ định. Mỗi run xuất ba file CSV, JSONL và manifest trong thư mục run. Cập nhật script tạo notebook và hướng dẫn merge từ thư mục kết quả.
- CPU PASS: tải thật bundle từ GitHub, so sánh toàn bộ nội dung với workspace, chạy 00_check (12/50/50/100/1599/1699 câu), compile 16 notebook, preflight 13 generator và chọn đầu vào hai Judge. Kiểm tra luồng `GH_TOKEN` bằng HTTP/Colab Secrets giả lập. `scripts/test_pipeline.py` PASS với test doubles, checkpoint, export, merge và paired analysis. Chưa tải trọng số hay chạy inference GPU.

## 2027-01-01 — Evaluation v2
- Audit smoke E1: 8 model có 96 prediction records; 94 ok, 2 incomplete (DeepSeek); 31 length-cap. Mistral và Vistral-Legal chỉ có manifest, Vistral-7B và hai ViLegal base chưa thấy kết quả trong Drive đã kiểm. Đây không phải điểm chính thức.
- Chốt: Python metrics chạy độc lập; rubric K/P/C/R 0–4, P null trên silver. Tách version 1.0/2.0, weighted kappa, normalized MAE, phiếu người v2.
- Giữ nguyên dataset, prompts inference, 14 notebook inference/check và bundle cũ. Bundle evaluation riêng, 3 notebook; không chạy lại inference chỉ vì thay rubric.
- Kiểm thử CPU và Python trên snapshot smoke có sẵn (94 ok, hai run manifest-only). BERTScore thật và hai LLM judge chưa chạy tại môi trường sửa source; dùng test double kiểm tra logic. Chưa push GitHub.
- Lỗi model inference đã audit vẫn cần xử lý riêng: PhoGPT lặp/length, DeepSeek thiếu final, Mistral protobuf, Vistral-Legal CUDA, Vietnam-Law-Llama3 PEFT chưa đồng bộ vào inference source.

### Đồng bộ evaluation v2 vào repository

- Đồng bộ 30 file theo UPDATE_CODEX.md, chuyển hai Judge sang `notebooks/evaluation/`. Kiểm tra SHA256 trước và sau đồng bộ của 34 file được bảo vệ, gồm dataset/splits, inference prompts, 14 notebook inference/check, inference bundle và kết quả hiện có; tất cả giữ nguyên byte.
- Chạy `python scripts/test_evaluation_v2.py` và `python scripts/test_pipeline.py` thành công. Evaluation bundle SHA256 `3ca22a2a89057395ad596b75608f6a1eb0b420541e20ab36edad79a05a314c28` khớp cả ba notebook và toàn bộ 34 thành phần trong bundle khớp workspace. Không chạy inference GPU, BERTScore thật hoặc Judge thật trong lần đồng bộ này.

### Chuẩn hóa tên file và thư mục

- Đổi tên thành `dataset/basis_audit.csv`, `configs/rubric.json`, `scripts/test_evaluation.py`, `notebooks/evaluation/vntlqa-eval.zip`. Nội dung audit CSV và rubric JSON giữ nguyên byte. Các output mới dùng `results/evaluation/`, `MyDrive/VNTLQA_eval` và `human_scores_template.csv`. Đường dẫn inference Drive hiện có giữ nguyên để đọc checkpoint.
- Tạo lại evaluation bundle SHA256 `06e9043f80bedaa252314ed4215f41e0bd802d324a520bdf3fd1b8fa3dc4afec` và đồng bộ ba notebook. Giữ nguyên SHA256 dataset và inference bundle. Phiên bản rubric/metrics vẫn được ghi trong cấu hình và manifest.
