# Quy tắc làm việc với VNTLQA

- Trả lời bằng tiếng Việt. Không sửa nguyên văn câu hỏi/câu trả lời hay mã trong dataset/vntlqa.csv; SHA256 lưu trong split_manifest.json.
- Không thêm căn cứ hoặc ngày hiệu lực từ suy đoán. Ngày đăng chỉ là metadata. Đánh giá thời điểm chỉ dùng hồ sơ approved trong temporal_review.csv.
- Giữ config tập trung trong configs/; code trong src/vntlqa/ và scripts/; notebook là điều phối. Không phát sinh file ngoài cấu trúc.
- Không gọi API trả phí. Không đưa HF_TOKEN vào mã, notebook output hoặc Git.
- Các kết quả thực nghiệm phải đến từ file run thật: model/revision, hash input, config, seed, runtime. Không tự điền số giả hoặc coi phân tích tự động là xác nhận pháp lý.
- Không đụng test để chỉnh prompt. Dùng calibration_dev, chốt ở calibration_validation rồi mới test. Không dùng reference answer làm input sinh, trừ phần evidence pháp luật độc lập E4 (không có đáp án).
- Không sửa/chuyển kết quả cũ. Mỗi lần thay config, input hoặc GPU/runtime dùng run ID mới. Log thay đổi vào research_log.md.
- Thiếu hoặc lỗi một sample được ghi trạng thái; không âm thầm bỏ khỏi mẫu số. Không ghi đè các file rà soát của người.
