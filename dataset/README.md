# Dataset VNTLQA v3 final

## Dữ liệu chính
`vntlqa.csv` là bản sao byte-for-byte của `vn_traffic_law_qa_v3_final.csv` sau khi loại 61 câu chưa giải quyết được căn cứ ở phiên bản v3. 1.699 câu còn lại. Không đổi header hoặc text.

| Cột gốc | Ý nghĩa |
|---|---|
| Mã | ID duy nhất, giữ nguyên TT... |
| Ngày đăng | ngày ghi nhận nguồn (dd/mm/yyyy), không nhất thiết là ngày trả lời |
| Câu hỏi | nguyên văn câu hỏi |
| Câu trả lời | nguyên văn câu trả lời được thu thập |
| Số dấu hỏi | thông tin thống kê gốc |
| Nguồn | tên miền |
| Link | URL hỏi đáp |
| Căn cứ pháp lý | căn cứ bổ sung từ audit v3; mức hoàn chỉnh khác nhau |
| Link căn cứ pháp lý | URL tài liệu luật đã ghi nhận |

`vntlqa_metadata.csv` (join theo Mã, 1:1):

- publication_date: ISO YYYY-MM-DD, không suy diễn thời điểm áp dụng.
- publication_period: before_2025/from_2025 (nhóm mô tả).
- source, question_marks, question_words, answer_words, basis_chars: thông tin mô tả; từ phân tách theo whitespace.
- basis_review_status: trạng thái audit v3; basis_quality_group chỉ gom automatic_no_issue/needs_review. Các số basis_corpus_count, basis_excerpt_count, basis_link_only_count, basis_audit_notes truy lại audit, rỗng = chưa có số liệu.
- split: calibration_dev, calibration_validation hoặc test; in_smoke (0/1), temporal_candidate và temporal_reserve (0/1).
- Không dùng metadata của câu trả lời làm input sinh.

## Rà soát temporal

`temporal_review.csv` chứa 100 calibration, 200 test candidate và 50 test reserve. Tất cả pending. Mỗi câu được duy trì một dòng; nếu bất đồng, lưu phiếu riêng và phân xử trước approve. Đọc câu hỏi, nguồn gốc và văn bản chính thức có thể kiểm tra. Không tự đổi câu hỏi/câu trả lời gốc; điền đáp án đã rà soát riêng.

| Trường | Quy tắc |
|---|---|
| review_status | pending / approved / excluded; chỉ approved được đưa vào E3/E4 |
| reference_date | mốc áp dụng YYYY-MM-DD; xác định theo tình huống, hoặc mốc giả định rõ ràng |
| reference_date_basis | lý do chọn mốc, bằng chứng nguồn; ngày đăng chỉ có thể được dùng nếu phù hợp và có kiểm tra |
| event_date | ngày sự việc nếu xác minh được, để rỗng nếu không |
| reference_answer | đáp án tại mốc, có lập luận, phân biệt dữ kiện giả định |
| reference_evidence | trích nguyên văn pháp luật đủ phạm vi cần thiết; không chứa đáp án mẫu |
| reference_citations_json | JSON list, một mục mỗi điều/khoản/điểm, có thời gian hiệu lực và nguồn |
| comparison_date / answer / evidence / citations_json | mốc đối chứng và đáp án/nguồn; điền đủ nếu kết luận changed/unchanged |
| rule_change_status | changed / unchanged / not_assessed |
| transition_rule | quy định chuyển tiếp và giải thích nếu liên quan |
| reviewer1, reviewer2, adjudicator | hai người độc lập, người phân xử nếu bất đồng |
| notes | ghi vấn đề, nguồn, nội dung chưa chắc chắn |

Ví dụ **cú pháp minh họa**, không phải dữ liệu pháp luật:
```json
[{"document":"<số hiệu văn bản đã xác minh>","article":"<điều>","clause":"<khoản hoặc null>","point":null,"valid_from":"<YYYY-MM-DD>","valid_to":null,"source_url":"https://<nguồn đã kiểm tra>"}]
```
valid_to là ngày cuối còn hiệu lực theo quy ước của benchmark, null chỉ khi chưa có ngày kết thúc áp dụng được xác định tại mốc, không phải thiếu tra cứu. Trường hợp chuyển tiếp ngoại lệ không biểu diễn bằng khoảng hiệu lực thông thường: đánh dấu pending hoặc excluded, thảo luận schema trước chốt. Không cưỡng ép ngày.

Review đủ điều/khoản và hiệu lực, tránh đưa căn cứ phát sinh sau ngày tham chiếu; nếu văn bản ngắn/không đủ, đánh dấu excluded hoặc not_assessed khi phù hợp. Ngày đối chứng phải khác ngày tham chiếu. Không yêu cầu câu trả lời từ web tương ứng đúng ngày đăng. Để đảm bảo độc lập, sử dụng 2 bản review riêng và 1 bản phân xử. Chốt temporal_review.csv trước khi tạo bundle cho E3/E4 và judge gold. Không chạy E3/E4 với pending.

## Tái lập

`python scripts/build_metadata.py` tạo metadata + split và template từ CSV + basis_audit_v3.csv. Script sẽ dừng nếu template đã có nội dung review. Không chỉnh split gốc khi đã chạy chính. Tệp CSV UTF-8; metadata/template UTF-8 BOM để đọc trên Excel. File CSV nguồn không đưa qua Excel rồi lưu lại vì sẽ đổi byte/hash.

## Tệp chạy theo mức độ (không random lại)
`splits/smoke_12.csv` (12 trong dev), `splits/calibration_100.csv` (50 dev + 50 validation), `splits/full.csv` (1.699), `splits/test_1599.csv` (test độc lập). Các file chỉ có Mã, split và nguyên văn câu hỏi; đáp án/căn cứ vẫn ở CSV gốc cho judge. SHA trong splits/manifest.json được kiểm tra khi load data. Tạo lại bằng `python scripts/export_splits.py` từ metadata frozen nếu cần, không tự chọn lại ID. Full chứa calibration; không báo cáo 1.699 như test độc lập.
