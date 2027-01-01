# VNTLQA — Vietnamese Traffic Law Question Answering Benchmark

**Tên nghiên cứu đề xuất (EN):** *VNTLQA: Benchmarking Large Language Models on Vietnamese Road Traffic Law Question Answering with Temporal and Citation-Aware Evaluation*

**Tên tiếng Việt:** *VNTLQA: Đánh giá mô hình ngôn ngữ lớn trên bài toán hỏi đáp pháp luật giao thông đường bộ Việt Nam theo thời điểm và căn cứ pháp lý.*

**Trạng thái (01/01/2027):** dataset v3 (1.699 câu) giữ nguyên. Smoke E1 có 96 bản ghi từ 8 generator, 94 ok; Mistral và Vistral-Legal chỉ có manifest. Evaluation v2 kết hợp Python metrics và K/P/C/R 0–4. Chưa có formal judge, gold temporal được duyệt hoặc kết luận benchmark chính thức.

![Thiết kế thực nghiệm](assets/02_experimental_design.png)

## 1. Bài toán và động lực

Người dân đặt câu hỏi pháp luật bằng ngôn ngữ tự nhiên, có thể mô tả nhiều tình huống và nhiều văn bản. LLM cần trả lời đúng nội dung, dẫn căn cứ có thể đối chiếu, áp dụng đúng quy định tại thời điểm cần tư vấn và giải thích việc áp dụng. Trong lĩnh vực giao thông đường bộ, thay đổi văn bản có thể làm cho một câu trả lời hợp lý ở một thời điểm không còn phù hợp ở thời điểm khác.

VNTLQA sử dụng câu hỏi và câu trả lời đã công bố trên nguồn tư vấn/trợ giúp pháp lý Việt Nam; các câu trả lời gốc không do nhóm sinh ra. Căn cứ pháp lý và đường dẫn được bổ sung trong quá trình xây dựng v3. Đây là bộ tham chiếu có nguồn (**silver reference**), không mặc nhiên là đáp án đã được chuyên gia xác nhận toàn bộ.

Mục tiêu là xây dựng và thực nghiệm một benchmark có thể tái lập, xác định các dạng lỗi của LLM và đánh giá một số điều kiện cung cấp thông tin. Không huấn luyện mô hình trên 1.699 câu trong thiết kế hiện tại, không triển khai hệ thống tư vấn pháp luật thực tế.

## 2. Research gaps và research questions

Xem [literature_review.md](literature_review.md) để biết nguồn, lập luận và giới hạn của các công trình liên quan. Các khoảng trống dưới đây là những câu hỏi thực nghiệm cụ thể của dự án, không khẳng định chưa từng có công trình nghiên cứu thời gian.

| RQ | Động lực từ nghiên cứu | Câu hỏi của chúng ta | Thực nghiệm |
|---|---|---|---|
| RQ1 | Các benchmark luật tiếng Việt và mô hình pháp luật đã có, nhưng điều kiện thử nghiệm và phân bố nhiệm vụ khác nhau [1–3]. | Các mô hình mở đa ngôn ngữ, tiếng Việt và chuyên biệt pháp luật Việt Nam thể hiện thế nào trên cùng bộ hỏi đáp giao thông thực tế, khi giữ nguyên prompt và dữ liệu? | E1, so sánh model, phân tích theo nguồn/nhóm thời gian đăng và lỗi |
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
| `dataset/splits/` | CSV cố định chứa ID, split và câu hỏi; 12, 100, 1.699 và test 1.599; hash trong manifest riêng |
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

Mọi ký hiệu E1–E4 là điều kiện sinh câu trả lời, không phải các split. Nhánh reasoning, base và model khác quantization/backend cần đánh dấu riêng, không diễn giải như cùng cấu hình tuyệt đối. Mỗi model trong cùng điều kiện dùng cùng prompt, seed theo ID, trần token và precision đã khai báo (ngoại lệ model-specific ghi ở registry); kiến trúc và template chính thức khác nhau nên không diễn giải điều kiện so sánh thành thí nghiệm chỉ thay một nhân tố kiến trúc.

## 5. Models đăng ký trước

Panel gồm 13 generator: 5 general, 1 reasoning, 2 Vietnamese, 3 Vietnamese Legal chat/completion, 2 Vietnamese Legal Base. Tất cả là checkpoint ứng viên, phải vượt qua smoke và xác minh quyền/checkpoint thực tế trước chạy chính; không gọi API inference tính phí. Các repo có thể thay đổi, không tự đổi sang model khác khi lỗi. Các model cũ không được chọn vẫn giữ registry với panel optional, không có notebook riêng trong bộ này.

| Notebook trong smoke_test | Checkpoint | Secret Colab | Ghi chú |
|---|---|---|---|
| 01_qwen3_4b | [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) | `HF_TOKEN_QWEN3_4B` | General 4B, thinking off |
| 02_qwen3_8b | [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) | `HF_TOKEN_QWEN3_8B` | General 8B, thinking off |
| 03_gemma3_4b | [google/gemma-3-4b-it](https://huggingface.co/google/gemma-3-4b-it) | `HF_TOKEN_GEMMA3_4B` | General, gated, multimodal processor text-only |
| 04_llama31_8b | [meta-llama/Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) | `HF_TOKEN_LLAMA31_8B` | General, gated |
| 05_mistral_7b | [mistralai/Mistral-7B-Instruct-v0.3](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3) | `HF_TOKEN_MISTRAL_7B` | General |
| 06_deepseek_r1 | [deepseek-ai/DeepSeek-R1-Distill-Qwen-7B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B) | `HF_TOKEN_DEEPSEEK_R1_7B` | Reasoning distilled; 4.096 token |
| 07_phogpt_4b | [vinai/PhoGPT-4B-Chat](https://huggingface.co/vinai/PhoGPT-4B-Chat) | `HF_TOKEN_PHOGPT_4B` | Vietnamese, gated, legacy remote code, BF16/FP16 |
| 08_vistral_7b | [Viet-Mistral/Vistral-7B-Chat](https://huggingface.co/Viet-Mistral/Vistral-7B-Chat) | `HF_TOKEN_VISTRAL_7B` | Vietnamese, gated |
| 09_lawvina | [NLP-SoICT/LawVinaLlama](https://huggingface.co/NLP-SoICT/LawVinaLlama) | `HF_TOKEN_LAWVINALLAMA` | Legal 7B, nguy cơ overlap TVPL; 1.024 token |
| 10_vistral_legal | [chillies/vistral-legal-chat-q4](https://huggingface.co/chillies/vistral-legal-chat-q4) | `HF_TOKEN_VISTRAL_LEGAL` | Legal, GGUF Q4_K_M / llama.cpp GPU |
| 11_law_llama3 | [phamff/vietnam-law-llama3](https://huggingface.co/phamff/vietnam-law-llama3) | `HF_TOKEN_VIETNAM_LAW_LLAMA3` | Legal; model card có, file weights chưa xác minh độc lập |
| 12_vilegal_q3 | [ntphuc149/ViLegalQwen3-1.7B-Base](https://huggingface.co/ntphuc149/ViLegalQwen3-1.7B-Base) | `HF_TOKEN_VILEGAL_QWEN3` | Legal Base, 1.72B, context 4.096, output 512 |
| 13_vilegal_q25 | [ntphuc149/ViLegalQwen2.5-1.5B-Base](https://huggingface.co/ntphuc149/ViLegalQwen2.5-1.5B-Base) | `HF_TOKEN_VILEGAL_QWEN25` | Legal Base, 1.54B, context 2.048, output 512 |

Token riêng là tên Secrets, không phải 13 token khác nhau: có thể dùng cùng giá trị Read token nếu tài khoản HF đã được cấp quyền. Gated dự kiến Gemma3, Llama3.1, PhoGPT, Vistral, Aya; các repo còn lại thử public, nếu có 401/403 thì kiểm tra model card rồi thêm Secret tương ứng. Không gửi token qua file/chat.

**Nhánh chuyên luật:** LawVinaLlama công bố dùng Q&A của Thư Viện Pháp Luật, nguồn cũng chiếm phần lớn VNTLQA. Kiểm tra trùng chính xác/gần trùng nếu tiếp cận được dữ liệu train; nếu không, mô tả contamination chưa định lượng. Vistral-Legal model card mô tả QLoRA với khoảng 31k Q&A, bản công bố ở repo nêu trên là GGUF Q4_K_M; không quant NF4 lần nữa. Vietnam-Law-Llama3 công bố dựa Llama-3-8B-Instruct nhưng không đủ thông tin data/cutoff và chưa kiểm tra được tree trực tiếp. Preflight sẽ kiểm tra config + weights, dừng nếu repo chỉ có README/adapter. Không thay bằng Llama khác âm thầm. ViLegalQwen là checkpoint continual-pretraining base (không instruction-tuned) từ ViLegalLM [3], không so trực tiếp như cùng điều kiện với chat model. Dùng completion prompt và giới hạn context/budget riêng. Các so sánh giữa model khác backend, quantization, training/cutoff là mô tả, không phải kiểm định nhân quả của legal fine-tuning. Xem model card từng checkpoint trước chạy, ghi các ngoại lệ vào manifest.

**Hai trọng tài:** [GPT-OSS-20B](https://huggingface.co/openai/gpt-oss-20b) (Harmony, native MXFP4) và [Aya Expanse 32B](https://huggingface.co/CohereLabs/aya-expanse-32b) (Cohere, đa ngôn ngữ). Hai họ tách khỏi các generator chính, nhưng không bảo đảm khách quan; phải kiểm định độ đồng thuận trên mẫu người rà soát. Aya đặt giới hạn context bảo thủ 8.192 token trong implementation Transformers; ghi context_overflow thay vì cắt tham chiếu. Aya cần GPU đủ VRAM; nếu không chạy được, ghi rõ và lựa chọn thay thế trên dev trước khi chốt; không tự đổi checkpoint giữa test.

## 6. Config và quy tắc tái lập

| Tệp config | Nội dung |
|---|---|
| `configs/common.json` | seed 42 theo ID, batch 1, NF4 4-bit mặc định, BF16 nếu GPU hỗ trợ (FP16 nếu không), 1.536 output tokens mặc định, sampling 0.7 / top_p 0.8 / top_k 20, không cắt prompt |
| `configs/models.json` | ID checkpoint, họ, panel, adapter, context, môi trường, revision, tên Secret, ngoại lệ token/quantization |
| `configs/reasoning.json` | 4.096 output tokens, temperature 0.6 / top_p 0.95 / top_k 20, chế độ thinking |
| `configs/judge.json` | rubric 2.0 (0–4), 2.048 output tokens; Aya greedy; GPT-OSS native, reasoning effort low, sampling ghi trong manifest |
| `configs/prompts.json` | prompt inference E1–E4 giữ nguyên; trường judge 1.0 lưu provenance lịch sử |
| configs/rubric_v2.json | rubric và prompt riêng của judge v2 |
| configs/metrics.json | cấu hình Python metrics, BLEU, BERTScore |

**Shared config:** đây là một bộ JSON tập trung, không tạo thêm shared_config.py trùng lặp. Notebook chỉ khai báo model, split, experiment, shard; src/vntlqa đọc toàn bộ config và ghi manifest. Mọi thay đổi prompt/seed phải thực hiện một lần ở configs rồi đóng gói lại cùng SHA; không sửa riêng trong notebook.

Cùng seed **không** bảo đảm bit-identical trên GPU khác. Chốt GPU class/precision và phiên bản phần mềm trong từng báo cáo; ưu tiên cùng GPU cho các cặp thử nghiệm. Tôi đề xuất A100 40GB hoặc GPU đủ VRAM. T4 có thể chạy checkpoint nhỏ; khác BF16/FP16 cần ghi rõ và không gộp mù: chữ ký của lượt chạy chứa môi trường thực tế, do đó khác GPU/package sẽ tách thành nhóm riêng khi merge. GPT-OSS dùng environment modern riêng; PhoGPT dùng environment pho, Vistral-Legal dùng environment gguf; model thông thường dùng standard. Nếu cài package xung đột, dừng và chỉnh **trên smoke**, lưu version vào log, không tự chuyển precision/adapter khi chạy test. Không gửi token vào file.

Các tệp `requirements-*.txt` là môi trường dự kiến, chưa được chạy GPU trong lần chuẩn bị này. Run lưu phiên bản cài thực tế, revision của model, config, SHA256 nguồn/config/code và GPU. Phiên bản dependency ngoài Transformers dùng khoảng tương thích; sau smoke lưu version cụ thể để cả nhóm dùng giống nhau. Đóng băng revision trước khi chạy chính (script bên dưới).

## 7. Đánh giá kết hợp (RQ4)

![Đánh giá và hiệu chuẩn](assets/03_evaluation_protocol.png)

Hai nhánh đánh giá dùng cùng tham chiếu, ID và điều kiện thực nghiệm; **không cộng các độ đo thành một điểm tổng tùy ý**. Trùng khớp tham chiếu không chứng minh tính đúng luật.

### 7.1. Python metrics (v2.0)

| Độ đo | Định nghĩa |
|---|---|
| ROUGE-L | F1 của longest common subsequence trên token từ Unicode NFC, casefold (0–1); vượt 10 triệu ô LCS → null |
| Legal Citation Precision, Recall, F1 | So sánh tập cặp số hiệu văn bản + điều trong cùng đoạn (0–1); không tự đoán khoản/điểm hoặc phiên bản |
| Monetary Precision, Recall, F1 | So sánh tập giá trị VND rõ ràng, hỗ trợ triệu/nghìn/tỷ và khoảng tiền phổ biến (0–1) |
| Coverage (run) | Số ID sinh câu trả lời hợp lệ / tổng ID dự kiến của cohort |
| Answer Coverage | Recall từ vựng có clipping: số token tham chiếu khớp theo số lần xuất hiện / tổng token tham chiếu (0–1); không phải độ đầy đủ về ý nghĩa |
| BERTScore Precision, Recall, F1 | mBERT cased đa ngôn ngữ, layer 9, không IDF, không baseline rescale; ghi SHA model; quá 512 token gồm special tokens → null, không cắt ngầm |
| BLEU | 1–4 gram, token từ như ROUGE-L, exponential smoothing, effective order, brevity penalty (0–100); cả sentence mean và corpus BLEU |

Citation và Monetary là heuristic đối chiếu tham chiếu, không xác minh luật hoặc ngữ nghĩa mức phạt. Nếu tham chiếu không có citation/tiền trích được thì điểm tương ứng null. Đáp án failed/missing không được chấm chất lượng, nhưng nằm trong mẫu số Coverage. Báo cáo n mỗi metric, length_cap, số BERTScore quá dài. So sánh model trên cùng ID có dữ liệu. BERTScore raw không phải phần trăm; BLEU tùy biến này không đồng nhất với mọi cấu hình SacreBLEU.

### 7.2. LLM-as-a-Judge (rubric 2.0)

**Silver vs gold:** E1/E2 chấm mức phù hợp với câu trả lời công bố và căn cứ tham chiếu; không gọi là accuracy pháp lý. P và xác nhận hallucination không được chấm trên silver. Gold là subset có mốc, văn bản và đối chiếu ít nhất hai thành viên; nếu không có chuyên gia luật, gọi là researcher-reviewed gold.

| Trục | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| K: nội dung | Sai/thiếu cốt lõi | Phần lớn sai/thiếu | Đúng một phần, còn lỗi trọng yếu | Kết luận chính đúng, thiếu nhỏ | Đúng đủ trọng yếu |
| P: thời điểm | Sai mốc/phiên bản trọng yếu | Phần lớn sai | Còn lỗi hiệu lực quan trọng | Đúng mốc chính, thiếu nhỏ | Đúng mốc, phiên bản và chuyển tiếp |
| C: căn cứ | Sai/thiếu cốt lõi | Phần lớn sai/thiếu | Khớp một phần, thiếu quan trọng | Căn cứ chính khớp | Đủ và được tham chiếu/evidence chứng minh |
| R: lập luận | Mâu thuẫn/sai áp dụng | Phần lớn sai | Còn hổng logic quan trọng | Logic chính nhất quán | Áp dụng đủ, nhất quán |

Null = không đủ căn cứ hoặc không áp dụng; **không quy đổi null thành 0**, không thưởng độ dài hay format IRAC. Mỗi trục báo cáo mean trên 4 và n. Không xếp hạng theo tổng bốn trục khi P null. Rubric 1.0 (0–2) và rubric 2.0 (0–4) tách phiên bản; không nhân đôi điểm cũ.

Hai judge chấm mù độc lập. Mode plain là đánh giá chính, chỉ nhận câu hỏi, candidate và reference/evidence. Mode rule là ablation RQ4: thêm tín hiệu citation, monetary, ROUGE-L, BLEU và answer coverage, không cấp BERTScore hay điểm judge kia. Hai judge đồng thuận từng trục khi cùng điểm khác null; bất đồng chuyển review. Chỉ gắn verified_contradiction khi có evidence; silver luôn undetermined và temporal_status=not_assessed.

### 7.3. Hiệu chuẩn và báo cáo

Dev 50 câu để thử rubric/heuristic; validation 50 câu để kiểm tra sau khi chốt; test 1.599 câu độc lập. Hai người chấm mù, người thứ ba phân xử. Lưu rubric_version, score_max và phiếu từng người; exact agreement, Cohen kappa, quadratic weighted kappa, MAE, normalized MAE và mẫu số riêng. Không chỉnh theo test. Nếu agreement thấp, báo cáo hạn chế và chấm người thêm. Ghép cặp chỉ cùng ID/điều kiện có cùng cấu hình, revision, scope và rubric. Không gộp calibration với test.

Xem [evaluation/README](notebooks/evaluation/README.md) để chạy trên Colab, Terminal và đọc kết quả.

## 8. Tổ chức workspace

```text
VNTLQA/
├── README.md
├── literature_review.md
├── research_log.md
├── assets/                     # PNG + SVG
├── dataset/
│   ├── vntlqa.csv
│   ├── vntlqa_metadata.csv
│   ├── basis_audit_v3.csv
│   ├── split_manifest.json
│   ├── temporal_review.csv
│   ├── splits/                 # smoke_12.csv, calibration_100.csv, full.csv, test_1599.csv
│   └── README.md
├── configs/                    # model registry, common, prompt, judge, reasoning
├── notebooks/
│   ├── smoke_test/             # 00 kiểm tra, 01–13 inference, bundle cũ đã pin
│   └── evaluation/             # 00 Python metrics, 90–91 judge v2, bundle riêng
├── src/vntlqa/                 # data, model adapters, inference, judge, evaluation, runtime
├── scripts/                    # tái lập metadata, đóng gói, hợp nhất, phân tích
├── requirements-standard.txt
├── requirements-modern.txt
├── requirements-pho.txt
├── requirements-evaluation.txt
├── requirements-gguf.txt
└── results/
    ├── incoming/               # thư mục kết quả tải từ Colab
    └── merged/                 # báo cáo và file JSONL hợp nhất
```

## 9. Chạy với VSCode và Colab Pro (nhiều tài khoản độc lập)

### Bắt đầu nhanh

1. Dùng thư mục [notebooks/smoke_test/](notebooks/smoke_test). 14 notebook inference/check tự tải `vntlqa-colab-bundle.zip` từ GitHub theo commit `b5ef854e1af5d7ad8d2cf2ae8d7ef410de97cc7e`, kiểm tra SHA256 rồi giải nén vào bộ nhớ runtime. Nếu repository private, cấp `GH_TOKEN` (quyền đọc Contents) trong Colab Secrets và bật Notebook access.
2. Mở `00_check.ipynb` để kiểm kê trên CPU. Với inference và judge, chọn Runtime > Change runtime type > GPU (L4 ưu tiên, A100 cho judge/mẫu lớn).
3. Mở notebook riêng của model được giao. Giữ `RUN_MODE="smoke_12"`, `EXPERIMENT="E1"` và `RUN_TAG="r01"`; chạy lần lượt các cell. Drive cá nhân dùng để lưu kết quả và checkpoint. Tạo HF Secret đúng tên ở bảng model, bật Notebook access; nếu model public có thể không cần. Không commit token.
4. Chạy 12 câu E1, rồi E2. Kiểm tra status/coverage, output tiếng Việt, template và log. Sao chép SHA revision in ra (hoặc trong manifest) để điền REVISION. Khi cả nhóm chốt checkpoint, có thể pin tập trung trong models.json theo SHA đã xác minh; hoặc chạy `python scripts/lock_models.py` với Read token trong biến môi trường. Khi thay đổi cấu hình inference, mới tạo lại inference bundle, commit/push và cập nhật pin. Không làm việc đó chỉ vì thay rubric. Bundle inference cũ giữ nguyên; evaluation v2 dùng bundle riêng.
5. Các chế độ:

| RUN_MODE | Số câu toàn cohort | Cách sử dụng |
|---|---:|---|
| smoke_12 | 12 | Debug, nằm trong dev |
| calibration_dev | 50 | Chỉnh prompt/rubric/config |
| calibration_validation | 50 | Sau khi chốt, kiểm định trên tập còn lại |
| calibration_100 | 100 | Chạy lại cả calibration nếu config đã chốt; không dùng để báo cáo test |
| test_1599 | 1.599 | Kết quả kiểm thử độc lập |
| full | 1.699 | Xuất toàn bộ; chứa cả 100 calibration, không coi toàn bộ là test độc lập |

   Validation/100/test/full yêu cầu CONFIRM_FROZEN=True và checkpoint pin (REVISION hoặc registry). Chọn E1/E2 bằng EXPERIMENT. E3/E4 chỉ dùng RUN_MODE temporal* sau khi approve hồ sơ temporal; hiện chưa có mẫu approved. E1 test có thể dùng kết quả cùng ID để so E3 trên gold. Không chạy full để chỉnh prompt. Full không bắt buộc nếu đã có calibration và test.

6. Phân công từng model một runtime. Nếu chia cùng một model, đặt SHARD_COUNT giống nhau (ví dụ 2), SHARD_ID riêng 0/1; ID chia quyết định bằng băm. Để hợp nhất cùng chữ ký cần cùng revision, config, GPU class/precision, phiên bản dependencies và bundle. Khác môi trường sẽ thành signature khác; không tự hợp nhất như một run đồng nhất.
7. Ví dụ thư mục `qwen3_4b_E1_smoke12_r01`. Tên có `_reason` khi bật reasoning và `_s0of2` khi chia shard. Checkpoint mỗi câu vào `MyDrive/VNTLQA_runs_v3/<RUN_NAME>/predictions.jsonl`. Resume với cùng run name, revision, config, shard, bundle và môi trường; RETRY_FAILED=True chạy lại lỗi. Đổi RUN_TAG khi thay môi trường hoặc chạy lượt mới. Mỗi run inference xuất đúng ba file `predictions.jsonl`, `predictions.csv`, `manifest.json`; thống kê nằm ở `manifest.summary`, CSV có trạng thái từng câu kể cả `missing`.
8. Sau khi push thư mục notebooks/evaluation lên GitHub, mở 00_python_metrics.ipynb, rồi 90_judge_gptoss.ipynb và 91_judge_aya.ipynb. Notebook tự đọc ZIP/folder trong MyDrive/VNTLQA_runs_v3, chọn cohort/experiment theo manifest, gồm cả r02. Lưu riêng ở MyDrive/VNTLQA_eval_v2. Python xuất metrics.csv, summary.csv, manifest.json; judge xuất judgments.jsonl, judgments.csv, manifest.json.
9. Copy prediction và judge vào results/incoming/; chạy python scripts/merge_results.py rồi python scripts/analyze_pairs.py. Python metrics chạy độc lập bằng python scripts/evaluate_predictions.py --incoming results/incoming --output results/eval_v2/python_smoke --cohort smoke --experiment E1. Thêm --skip-bertscore chỉ để kiểm tra nhanh. Phiếu chấm người: human_scores_template_v2.csv. Không ghi đè phiếu cũ, không trộn rubric.
10. Log mỗi đợt trong research_log.md; giữ nguyên thư mục run và revision. Không phát hành dữ liệu/trọng số khi chưa kiểm tra điều khoản nguồn.

### Gợi ý phân công 3 tài khoản Colab Pro

| Tài khoản A | Tài khoản B | Tài khoản C |
|---|---|---|
| Qwen3-4B, Gemma3-4B, PhoGPT, ViLegalQwen3 | Qwen3-8B, Llama3.1-8B, Vistral-Legal, ViLegalQwen2.5 | Mistral, DeepSeek-R1, Vistral, LawVinaLlama, Vietnam-Law-Llama3 |
| Judge GPT-OSS | Judge Aya | Kiểm kê, audit giao nhau, hợp nhất |

Số lượt inference **mỗi điều kiện:** 156 smoke, 1.300 calibration, 20.787 test, 22.087 full. E1 + E2 test = 41.574 lượt, chưa tính judge và temporal. Chạy từng đợt, ưu tiên E1 trước nếu thiếu GPU; không cần chạy tất cả cùng lúc. Nhánh Base và R1 có ngân sách khác, Vistral-Legal khác backend; báo cáo riêng hoặc chú rõ trên bảng mô tả.

## 10. Trạng thái và giới hạn

- Đã kiểm kê tệp v3 final 1.699 dòng; metadata và manifest được tạo lại; giữ nguyên CSV nguồn.
- Có 739 bản ghi căn cứ không bị cờ phát hiện trong audit máy; 960 bản ghi có trạng thái khác. Không phải 739 nhãn gold.
- Dữ liệu công khai có thể đã xuất hiện trong tiền huấn luyện, không đo được chính xác nhiễm dữ liệu; báo cáo như giới hạn.
- Ngày đăng khác thời điểm trả lời/hiệu lực; không chỉ dựa vào năm.
- Evaluation v2: kiểm thử CPU bằng test doubles và chạy Python diagnostics trên kết quả smoke có sẵn. BERTScore thật và LLM Judge 0–4 cần chạy trên Colab; chưa xác nhận calibration/validation.
- Không coi kết quả web tham chiếu hay LLM-as-a-judge là tư vấn pháp lý xác thực. Công bố kết quả sau kiểm định.

Tài liệu tham khảo đánh số [1]–[8] và phạm vi đã đối chiếu ở [literature_review.md](literature_review.md).
