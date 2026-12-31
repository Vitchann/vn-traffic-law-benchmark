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
