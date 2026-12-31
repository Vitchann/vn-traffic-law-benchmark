# VNTLQA — Vietnamese Traffic Law Question Answering Benchmark

**Tên nghiên cứu đề xuất (EN):** *VNTLQA: Benchmarking Large Language Models on Vietnamese Road Traffic Law Question Answering with Temporal and Citation-Aware Evaluation*

**Tên tiếng Việt:** *VNTLQA: Đánh giá mô hình ngôn ngữ lớn trên bài toán hỏi đáp pháp luật giao thông đường bộ Việt Nam theo thời điểm và căn cứ pháp lý.*

**Trạng thái (31/12/2026):** đã đóng băng bộ dữ liệu v3 (1.699 câu hỏi) và chuẩn bị mã thực nghiệm. Chưa có kết quả benchmark chính thức; chưa có tập gold theo thời điểm.

![Thiết kế thực nghiệm](assets/02_experimental_design.png)

## 1. Bài toán và động lực

Người dân đặt câu hỏi pháp luật bằng ngôn ngữ tự nhiên, có thể mô tả nhiều tình huống và nhiều văn bản. LLM cần trả lời đúng nội dung, dẫn căn cứ có thể đối chiếu, áp dụng đúng quy định tại thời điểm cần tư vấn và giải thích việc áp dụng. Trong lĩnh vực giao thông đường bộ, thay đổi văn bản có thể làm cho một câu trả lời hợp lý ở một thời điểm không còn phù hợp ở thời điểm khác.

VNTLQA sử dụng câu hỏi và câu trả lời đã công bố trên nguồn tư vấn/trợ giúp pháp lý Việt Nam; các câu trả lời gốc không do nhóm sinh ra. Căn cứ pháp lý và đường dẫn được bổ sung trong quá trình xây dựng v3. Đây là bộ tham chiếu có nguồn (**silver reference**), không mặc nhiên là đáp án đã được chuyên gia xác nhận toàn bộ.

Mục tiêu là xây dựng và thực nghiệm một benchmark có thể tái lập, xác định các dạng lỗi của LLM và đánh giá một số điều kiện cung cấp thông tin. Không huấn luyện mô hình trên 1.699 câu trong thiết kế hiện tại, không triển khai hệ thống tư vấn pháp luật thực tế.

## 2. Research gaps và research questions

Xem [literature_review.md](literature_review.md) để biết nguồn, lập luận và giới hạn của các công trình liên quan. Các khoảng trống dưới đây là những câu hỏi thực nghiệm cụ thể của dự án, không khẳng định chưa từng có công trình nghiên cứu thời gian.

| RQ | Động lực từ nghiên cứu | Câu hỏi của chúng ta | Thực nghiệm |
|---|---|---|---|
| RQ1 | Các benchmark luật tiếng Việt và mô hình pháp luật đã có, nhưng điều kiện thử nghiệm và phân bố nhiệm vụ khác nhau [1–3]. | Các mô hình mở đa ngôn ngữ, tiếng Việt và Đông Nam Á thể hiện thế nào trên cùng bộ hỏi đáp giao thông thực tế, khi giữ nguyên prompt và dữ liệu? | E1, so sánh model, phân tích theo nguồn/nhóm thời gian đăng và lỗi |
| RQ2 | Suy luận áp dụng luật là một thành phần quan trọng của legal QA [1,2]. | Việc yêu cầu cấu trúc IRAC có thay đổi chất lượng nội dung, căn cứ, lập luận và chi phí suy luận so với trả lời trực tiếp không? | E2 − E1, cùng model/câu/seed, không chấm thưởng định dạng |
| RQ3 | Căn cứ cũ, sai phiên bản và thiên lệch quy định mới đã được ghi nhận ở Việt Nam và quốc tế [4,5,7]. | Khi đưa mốc tham chiếu đã xác minh, lỗi áp dụng sai phiên bản thay đổi thế nào? Nếu được cung cấp đúng evidence pháp luật thì khoảng cải thiện ra sao? | E3 − E1 và E4 − E3, trên tập temporal đã rà soát, ghép cặp ID |
| RQ4 | LLM-as-a-judge có thiên lệch và cần so với đánh giá của người [5,8]. | Hai trọng tài thuộc họ khác nhau, rubric và tín hiệu đối chiếu tự động đạt mức đồng thuận và phù hợp với nhãn rà soát của nhóm ra sao? | plain vs rule; từng judge vs đồng thuận 2 judge; hiệu chuẩn và kiểm định bằng người |

**Đóng góp dự kiến:** (i) dữ liệu hỏi đáp giao thông có truy vết nguồn và metadata; (ii) giao thức so sánh có kiểm soát các điều kiện prompt, mốc thời gian, evidence; (iii) rubric, đánh giá độ đồng thuận và phân tích lỗi. Chỉ khẳng định đóng góp đã đạt sau khi có kết quả thật.

## 3. Dataset và thiết kế phân tập

![Thống kê bộ dữ liệu](assets/01_dataset_profile.png)

| Tệp | Vai trò |
|---|---|
| `dataset/vntlqa.csv` | Bộ v3 final đổi tên, giữ nguyên từng byte; 1.699 dòng, 9 cột |
| `dataset/vntlqa_metadata.csv` | ID, ngày đăng ISO, nguồn, độ dài, chất lượng căn cứ theo audit, phân tập |
| `dataset/basis_audit_v3.csv` | Audit gốc v3 phục vụ truy xuất provenance, gồm cả ID đã loại; không làm đầu vào mô hình |
| `dataset/split_manifest.json` | SHA256, seed, thống kê phân tập |
| `dataset/temporal_review.csv` | Mẫu phiếu rà soát theo thời điểm (350 dòng ứng viên; đang pending) |
| `dataset/README.md` | Từ điển dữ liệu, điều kiện phê duyệt, xử lý nguồn |

| Tập | Số câu | Mục đích |
|---|---:|---|
| Calibration dev | 50 | Xem lỗi, sửa prompt/rubric/config; chọn smoke 12 câu bên trong |
| Calibration validation | 50 | Kiểm tra thiết kế đã cố định và mức phù hợp trọng tài trên dữ liệu chưa dùng chỉnh |
| Test | 1.599 | Đánh giá chính E1/E2, không chỉnh prompt dựa vào test |
| Temporal candidates | 200 | Tập con của test, cần rà soát để tạo gold; 50 câu dự phòng cũng thuộc test |

Phân tầng theo thời gian đăng trước/từ 2025, nguồn và nhóm chất lượng căn cứ. Seed gốc 42, các nhánh có seed cố định. Các tập calibration và test rời nhau theo ID. Đây là benchmark zero-shot nên không cần train split; nếu sau này fine-tuning, phải lập thiết kế mới với dữ liệu huấn luyện riêng, ngăn rò rỉ câu hỏi gần trùng.

**Ngày đăng** được giữ nguyên và chuẩn hóa riêng trong metadata; không mặc định bằng ngày luật áp dụng. Không tự đổi ngày câu hỏi hoặc câu trả lời. Nhóm trước/từ 2025 chỉ là phân nhóm mô tả. Tập temporal phải kiểm tra mốc cần giải đáp, văn bản/hiệu lực và điều kiện chuyển tiếp khi liên quan. Số mẫu gold thực tế sẽ là số được approve; không hứa 200 gold nếu chưa đủ dữ kiện.

## 4. Thiết kế thực nghiệm

| ID | Input sinh câu trả lời | So sánh chính | Phạm vi |
|---|---|---|---|
| E1 — Direct | Câu hỏi nguyên văn + yêu cầu trả lời chung | Đường cơ sở | 1.599 test |
| E2 — IRAC | E1 + hướng dẫn Issue, Rule, Application, Conclusion | E2−E1 | Cùng 1.599 test |
| E3 — Temporal | E1 + mốc tham chiếu đã xác minh; ngày sự việc nếu xác minh được | E3−E1 | Cùng ID gold của test |
| E4 — Oracle evidence | E3 + trích đoạn luật đã xác minh, metadata điều/khoản/hiệu lực | E4−E3 | Cùng ID gold của test |

E1/E2 không nhận trường ngày đăng, câu trả lời, căn cứ hay link. Nếu câu hỏi gốc có ngày, giữ nguyên ngày đó. E3/E4 chỉ mở thông tin đã phê duyệt. E4 là giới hạn tham chiếu khi cung cấp đúng evidence (oracle), **không phải RAG** và không được đưa đáp án mẫu. So sánh E3/E4 với E1 trên cùng ID được chấm theo cùng gold. Với các mốc sau và trước sửa đổi, ghi rõ cặp quy định và dữ kiện giữ cố định; nếu chưa đủ evidence thì không kết luận sai thời điểm.

Mọi ký hiệu E1–E4 là điều kiện sinh câu trả lời, không phải các split. Nhánh reasoning bổ sung không tính chung vào bảng mô hình chính. Mỗi model trong cùng điều kiện dùng cùng prompt, seed theo ID, trần token và precision đã khai báo; kiến trúc và template chính thức khác nhau nên không diễn giải điều kiện so sánh thành thí nghiệm chỉ thay một nhân tố kiến trúc.

## 5. Models đăng ký trước

Chạy 8 mô hình chính có trọng số tải được (không gọi API tính tiền). Tên họ, mô hình gốc và license kiểm tra tại model card. Gating có thể cần xác nhận điều khoản Hugging Face; không phải chi phí API. Kiểm tra license, đặc biệt các điều khoản Gemma và Aya, trước khi tải/chia sẻ; chỉ tải trọng số chính thức trong môi trường của nhóm. Không coi nhóm model là các mẫu thống kê độc lập vì có chung kiến trúc/nguồn huấn luyện.

| Model key (chọn trong notebook) | Checkpoint | Lý do chọn |
|---|---|---|
| qwen3_4b | [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) | Quốc tế, cỡ nhỏ, so với PhoGPT/Gemma 4B |
| qwen3_8b | [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) | So sánh quy mô trong cùng thế hệ |
| qwen25_7b | [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) | Mốc thế hệ trước; đối chiếu Sailor2 |
| gemma3_4b | [Gemma 3 4B IT](https://huggingface.co/google/gemma-3-4b-it) | Họ Gemma, cỡ nhỏ |
| gemma4_12b | [Gemma 4 12B IT](https://huggingface.co/google/gemma-4-12B-it) | Họ Gemma mới hơn; nhánh environment modern |
| phogpt_4b | [PhoGPT-4B-Chat](https://huggingface.co/vinai/PhoGPT-4B-Chat) | VinAI, hướng tiếng Việt; checkpoint cũ cần smoke adapter |
| vistral_7b | [Vistral-7B-Chat](https://huggingface.co/Viet-Mistral/Vistral-7B-Chat) | Tiếng Việt, dựa Mistral |
| sailor2_8b | [Sailor2-8B-Chat](https://huggingface.co/sail/Sailor2-8B-Chat) | Hướng Đông Nam Á, bao gồm tiếng Việt |

**Bổ sung có kiểm soát:** Qwen3-14B (bật/tắt thinking) và [DeepSeek-R1-Distill-Qwen-14B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-14B) để quan sát reasoning, ngân sách token riêng. Không gộp vào so sánh chính vì budget suy luận khác.

**Hai trọng tài:** [GPT-OSS-20B](https://huggingface.co/openai/gpt-oss-20b) (Harmony, native MXFP4) và [Aya Expanse 32B](https://huggingface.co/CohereLabs/aya-expanse-32b) (Cohere, đa ngôn ngữ). Hai họ tách khỏi các generator chính, nhưng không bảo đảm khách quan; phải kiểm định độ đồng thuận trên mẫu người rà soát. Aya đặt giới hạn context bảo thủ 8.192 token trong implementation Transformers; ghi context_overflow thay vì cắt tham chiếu. Aya cần GPU đủ VRAM; nếu không chạy được, ghi rõ và lựa chọn thay thế trên dev trước khi chốt; không tự đổi checkpoint giữa test.

## 6. Config và quy tắc tái lập

| Tệp config | Nội dung |
|---|---|
| `configs/common.json` | seed 42 (derived per ID), batch 1, NF4 4-bit, BF16 nếu GPU hỗ trợ (FP16 nếu không), 1.536 output tokens, sampling 0.7 / top_p 0.8 / top_k 20, không cắt prompt |
| `configs/models.json` | ID checkpoint, họ, adapter, ngưỡng context bảo thủ, môi trường, revision |
| `configs/reasoning.json` | 4.096 output tokens, temperature 0.6 / top_p 0.95 / top_k 20, chế độ thinking |
| `configs/judge.json` | rubric 1.0, 2.048 output tokens; Aya greedy; GPT-OSS native, reasoning effort low, sampling ghi trong manifest |
| `configs/prompts.json` | prompt dùng chung, các điều kiện, rubric |

Cùng seed **không** bảo đảm bit-identical trên GPU khác. Chốt GPU class/precision và phiên bản phần mềm trong từng báo cáo; ưu tiên cùng GPU cho các cặp thử nghiệm. Tôi đề xuất A100 40GB hoặc GPU đủ VRAM. T4 có thể chạy checkpoint nhỏ; khác BF16/FP16 cần ghi rõ và không gộp mù: chữ ký của lượt chạy chứa môi trường thực tế, do đó khác GPU/package sẽ tách thành nhóm riêng khi merge. Gemma4/GPT-OSS dùng environment modern riêng; các model khác standard. Nếu cài package xung đột, dừng và chỉnh **trên smoke**, lưu version vào log, không tự chuyển precision/adapter khi chạy test. Không gửi token vào file.

`requirements-standard.txt` và `requirements-modern.txt` là môi trường dự kiến, chưa được chạy GPU trong lần chuẩn bị này. Run lưu phiên bản cài thực tế, revision của model, config, SHA256 nguồn/config/code và GPU. Phiên bản dependency ngoài Transformers dùng khoảng tương thích; sau smoke lưu version cụ thể để cả nhóm dùng giống nhau. Đóng băng revision trước khi chạy chính (script bên dưới).

## 7. Đánh giá (RQ4)

![Đánh giá và hiệu chuẩn](assets/03_evaluation_protocol.png)

**Silver vs gold:** E1/E2 toàn test chấm mức phù hợp câu trả lời tham chiếu nguồn; không gọi là accuracy pháp lý. P (temporal) và xác nhận hallucination không được chấm trên silver. Gold là subset có mốc, văn bản và đối chiếu của ít nhất hai thành viên; nếu nhóm không có chuyên môn luật, báo cáo đây là *researcher-reviewed gold reference* (không claim expert-validated).

Rubric K/P/C/R (0,1,2 hoặc null):

| Trục | 0 | 1 | 2 |
|---|---|---|---|
| K: nội dung | Sai/thiếu cốt lõi | Đúng một phần | Đúng và đủ trọng yếu |
| P: thời điểm | Sai phiên bản có evidence | Đúng một phần | Đúng mốc/điều kiện |
| C: căn cứ | Sai/thiếu cốt lõi | Khớp một phần | Khớp/được evidence chứng minh |
| R: lập luận | Mâu thuẫn/sai áp dụng | Một phần | Nhất quán, áp dụng phù hợp |

Null là không đủ căn cứ; **không đổi null thành 0**. Đúng định dạng không được thưởng. Citation matching chỉ đối chiếu số hiệu + điều cùng đoạn, không giả định số hiệu giống nhau là phiên bản giống nhau; nhóm cần rà soát khoản/điểm và phiên bản trên gold. ROUGE-L đơn vị từ, đối chiếu số tiền VND hiện rõ và đối chiếu citation là tín hiệu hỗ trợ; không thay thế đánh giá đúng luật. Các quy tắc không xử lý được viết tắt, đơn vị triệu/nghìn hoặc ngoại lệ phức tạp thì ghi nhận giới hạn.

Trạng thái thời gian: aligned_reference, valid_alternative, wrong_version, unsupported, underdetermined, not_assessed. Căn cứ chưa kiểm chứng không được gọi hallucination. Hai judge làm độc lập, không biết tên generator hoặc điều kiện, chấm plain và rule-aided trên cùng tập. Đồng thuận mỗi trục chỉ khi cả hai cho cùng điểm khác null; bất đồng được đưa ra review, không tự chọn điểm cao.

Nhóm ba người: hai người chấm độc lập bằng bảng mù, người thứ ba phân xử. Trên 50 dev, chốt rubric/prompt/heuristics; trên 50 validation, đánh giá độ phù hợp với người (Cohen's kappa, exact agreement, MAE; tính mẫu số riêng). Có thể chấm mẫu cân bằng theo model và điều kiện đã định trước trong mỗi tập, lưu danh sách prediction IDs và lý do chọn. Không xem kết quả judge trước khi chấm. Chỉ đưa judge đã kiểm định vào kết luận chính. Nếu đồng thuận thấp, báo cáo hạn chế và chấm thủ công thêm, không sửa rubric dựa test.

Báo cáo: coverage, lỗi generation/parse/length, số mẫu chấm được, điểm trung bình mỗi trục và CI ghép cặp; phân tích nhóm nguồn/nhóm ngày đăng và lỗi version trên gold. Chưa có nhãn đúng/sai nhị phân chính thức nên không dùng accuracy/F1 phân loại tổng quát để mô tả toàn bộ benchmark; citation F1 là chỉ báo riêng. So sánh model phải dùng cùng tập ID và báo cáo số bị thiếu.

## 8. Tổ chức workspace

```text
VNTLQA/
├── README.md
├── literature_review.md
├── research_log.md
├── AGENTS.md
├── assets/                     # PNG + SVG
├── dataset/
│   ├── vntlqa.csv
│   ├── vntlqa_metadata.csv
│   ├── basis_audit_v3.csv
│   ├── split_manifest.json
│   ├── temporal_review.csv
│   └── README.md
├── configs/                    # model registry, common, prompt, judge, reasoning
├── notebooks/                  # 00–06
├── src/vntlqa/                 # data, model adapters, inference, judge, evaluation, runtime
├── scripts/                    # tái lập metadata, đóng gói, hợp nhất, phân tích
├── requirements-standard.txt
├── requirements-modern.txt
└── results/
    ├── incoming/               # ZIP tải từ Colab
    └── merged/                 # báo cáo và file JSONL hợp nhất
```

## 9. Chạy với VSCode và Colab Pro (hai tài khoản độc lập)

1. Giải nén ZIP workspace, mở thư mục VNTLQA trong VSCode. Đảm bảo 2 CSV và split manifest không bị sửa khi mở Excel.
2. Chốt revision model trước đợt chạy: ở terminal VSCode chạy `python -m pip install huggingface_hub`, đăng nhập HF nếu cần (không ghi token vào repo), rồi `python scripts/lock_models.py qwen3_4b qwen3_8b qwen25_7b gemma3_4b gemma4_12b phogpt_4b vistral_7b sailor2_8b gpt_oss_20b aya_32b`. Nếu một model gated, xử lý quyền truy cập và chạy lại. Commit cùng file registry đã pin cho nhóm.
3. Tại root workspace chạy `python scripts/prepare_colab_bundle.py`. File `vntlqa_colab_bundle.zip` chứa dataset/config/src và dependencies; gửi cùng một bản cho từng thành viên. Không cần Drive chung. Không cần download dataset lại.
4. Mở Colab, File > Upload notebook, chọn `00_check_dataset.ipynb`, chạy để kiểm tra. Sang `01_direct.ipynb` và chọn GPU. Upload **cùng bundle** ở ô setup hoặc điền đường dẫn bundle trên Drive cá nhân. Mặc định lưu checkpoint Drive riêng; nếu không muốn mount, đặt USE_DRIVE=False.
5. Sửa MODEL_KEY, OWNER, COHORT, SHARD_ID, SHARD_COUNT. Chạy smoke mặc định 12 câu (chú ý notebook E3/E4 yêu cầu temporal đã approve). File kết quả được lưu sau từng câu. Một model/điều kiện mỗi runtime, tránh OOM do load model trước còn trong GPU. Kiểm tra file kết quả và error; chốt config trên dev + validation.
6. Khi chạy chính, `COHORT="test"` ở E1/E2; `COHORT="temporal"` E3/E4. Với hai người, ưu tiên phân model; nếu chia cùng model, dùng cùng SHARD_COUNT=2 và SHARD_ID=0/1. Nhãn OWNER khác nhau để tên ZIP khác nhau.
7. Chạy lại cùng run name, cùng revision, input, config và runtime để tiếp tục; nếu môi trường khác thì tên run mới. Runtime thu hồi: chạy ô export riêng nếu đã có checkpoint trên Drive, hoặc tiếp tục sau khi mount lại. RETRY_FAILED=True chỉ thử dòng lỗi.
8. Dùng `06_llm_judge.ipynb`: upload bundle và các ZIP prediction; chọn MODEL_KEY=gpt_oss_20b hoặc aya_32b, MODE=plain/rule, SCOPE=silver/gold. Chạy hai judge độc lập cùng danh sách prediction; ZIP kết quả cũng tải về. Chạy scope gold với đúng snapshot temporal, gồm E1/E2 tương ứng.
9. Mỗi người tải ZIP về và copy vào `results/incoming/` của workspace chung. Chạy `python scripts/merge_results.py`. Không giải nén thủ công nếu không cần. Trùng ID khác nội dung báo lỗi, không ghi đè tự động. Merge kiểm tra hash và coverage theo run đã nhận; đối chiếu kế hoạch toàn bộ 1.599 câu và đủ shard theo log. Bảng human mù nằm ở results/merged/human_scores_template.csv. Lưu bản chấm độc lập và bản phân xử; dùng `python scripts/merge_results.py --human path/to/adjudicated.csv` để đối chiếu.
10. Chạy `python scripts/analyze_pairs.py` sau merge; bảng ghép cặp theo cùng ID, judge/scope/mode và split. Kết quả chỉ có khi thực sự chạy mô hình.
11. Cập nhật [research_log.md](research_log.md) cho từng đợt và lưu run ZIP nguyên gốc. Không commit token hoặc trọng số model. Trước khi công bố dữ liệu cần kiểm tra điều khoản nguồn và yêu cầu của nhóm/tạp chí.

### Phân công gợi ý

| Thành viên A | Thành viên B |
|---|---|
| Qwen3-4B, Qwen3-8B, Gemma3-4B, PhoGPT | Qwen2.5-7B, Gemma4-12B, Vistral, Sailor2 |
| Judge GPT-OSS | Judge Aya |
| Hai người cùng độc lập rà soát temporal và human (người thứ ba phân xử) | Đồng bộ đúng snapshot/config |

Khối lượng E1/E2 chính: 8 × 2 × 1.599 = 25.584 lượt sinh; chưa tính gold E3/E4 và judge. Không bắt đầu toàn bộ ngay. Thực hiện smoke 12 câu, dev 50, validation 50 trước. Sau calibration chọn phạm vi judge/test khả thi và đăng ký trước; nếu chấm test theo mẫu thì báo cáo thiết kế và mẫu số, không gọi là chấm toàn bộ. Đối với RQ4 cần hiệu chuẩn cả plain/rule theo cùng mẫu. Nếu ngân sách Colab hạn chế, ưu tiên E1 toàn test rồi E2; RQ3 làm sau khi gold sẵn sàng.

## 10. Trạng thái và giới hạn

- Đã kiểm kê tệp v3 final 1.699 dòng; metadata và manifest được tạo lại; giữ nguyên CSV nguồn.
- Có 739 bản ghi căn cứ không bị cờ phát hiện trong audit máy; 960 bản ghi có trạng thái khác. Không phải 739 nhãn gold.
- Dữ liệu công khai có thể đã xuất hiện trong tiền huấn luyện, không đo được chính xác nhiễm dữ liệu; báo cáo như giới hạn.
- Ngày đăng khác thời điểm trả lời/hiệu lực; không chỉ dựa vào năm.
- Các notebook đã được compile; test CPU dùng test doubles kiểm tra phân tập, prompt isolation, temporal gate, checkpoint/resume, judge JSON, ZIP, merge và ghép cặp. Chưa chạy model thật trên Colab/GPU. Trước chạy lớn, kiểm tra smoke từng adapter và judge theo model card. Chạy lại kiểm thử CPU: python scripts/test_pipeline.py.
- Không coi kết quả web tham chiếu hay LLM-as-a-judge là tư vấn pháp lý xác thực. Công bố kết quả sau kiểm định.

Tài liệu tham khảo đánh số [1]–[8] và phạm vi đã đối chiếu ở [literature_review.md](literature_review.md).
