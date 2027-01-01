# Literature Review — VNTLQA

**Tài liệu làm việc cho bài nghiên cứu, 31/12/2026.** Nội dung này là bản thảo tổng hợp, không phải kết quả thực nghiệm của VNTLQA. Số liệu của công trình khác luôn đi cùng nguồn. Phiên bản preprint có thể thay đổi; cần lưu PDF/revision khi chốt manuscript. Không dùng việc một bài không nhắc một vấn đề để khẳng định cả lĩnh vực chưa nghiên cứu vấn đề đó.

## 1. Introduction (bản nháp có thể chỉnh để đưa vào bài)

Mô hình ngôn ngữ lớn (large language models — LLMs) có khả năng xử lý câu hỏi mở và tạo giải thích bằng ngôn ngữ tự nhiên, tạo điều kiện cho các ứng dụng truy xuất và hỏi đáp pháp luật. Tuy nhiên, việc đánh giá một câu trả lời pháp lý đòi hỏi nhiều hơn sự tương đồng ngôn ngữ với đáp án tham chiếu. Một câu trả lời cần phù hợp với tình huống, căn cứ vào văn bản liên quan và áp dụng quy định tại thời điểm thích hợp. Đối với tiếng Việt, những nghiên cứu về legal question answering (legal QA), benchmark suy luận pháp luật và mô hình thích nghi miền đã tạo cơ sở dữ liệu và phương pháp đánh giá quan trọng [1]–[3].

Trong môi trường pháp luật thay đổi theo thời gian, hệ thống hỏi đáp có thể viện dẫn quy định đã hết hiệu lực hoặc dùng phiên bản mới cho sự việc thuộc một giai đoạn trước. Nghiên cứu về ontology pháp luật Việt Nam [4] ghi nhận nhiều câu trả lời có liên kết căn cứ đến văn bản hiện không còn hiệu lực. Prior và cộng sự [5] thực nghiệm trên dữ liệu câu hỏi luật thành văn Đức để phân tích lỗi thời điểm; NitiBench+ [7] triển khai đánh giá dựa trên các phiên bản luật Thái Lan. Các kết quả này cho thấy cần xem xét tính phù hợp của phiên bản luật khi đánh giá legal QA. Chúng không cho phép suy ra rằng một câu trả lời lịch sử có trích dẫn văn bản hết hiệu lực hiện nay là sai.

Nghiên cứu đề xuất VNTLQA tập trung vào câu hỏi về giao thông đường bộ bằng tiếng Việt, được thu thập từ hai nguồn công bố hỏi đáp pháp luật. Bộ dữ liệu hiện tại có 1.699 câu hỏi và câu trả lời có nguồn truy vết. Nhóm dự kiến so sánh các mô hình trọng số mở trong bốn điều kiện: trả lời trực tiếp, hướng dẫn lập luận theo IRAC, cung cấp mốc thời gian đã xác minh, và cung cấp mốc kết hợp với trích đoạn luật đã được rà soát. Chất lượng được đánh giá theo nội dung, thời điểm, căn cứ pháp lý và lập luận, với sự phân biệt giữa tham chiếu từ nguồn công bố và mẫu đã được người rà soát. Nghiên cứu đồng thời khảo sát tính phù hợp của phương pháp LLM-as-a-judge có hiệu chuẩn [5], [8], nhằm xác định giới hạn của đánh giá tự động trong điều kiện nguồn lực nghiên cứu hạn chế.

## 2. Công trình liên quan và cách sử dụng

![Dữ liệu và các nhóm mô tả](assets/01_dataset_profile.png)

**Hình 1.** Thống kê thực tế từ file v3 final và metadata. Nhóm theo ngày đăng chỉ là mô tả, không xác định thời điểm áp dụng luật.

### 2.1. Legal QA và legal reasoning tiếng Việt

| Nguồn | Bài toán, dữ liệu, phương pháp đã đối chiếu | Kết quả/phát hiện có thể sử dụng | Hàm ý cho VNTLQA |
|---|---|---|---|
| [1] VLegal-Bench (2025, preprint) | Benchmark có grounding theo văn bản luật; 10.450 mẫu, nhiều tác vụ từ hỏi đáp, RAG đến suy luận và tình huống; gắn với các mức nhận thức theo Bloom, có quy trình chuyên gia gán nhãn và kiểm tra chéo. | Cung cấp một khung đánh giá rộng trên luật tiếng Việt. Không sao chép điểm model nếu chưa đọc bảng thực nghiệm đúng phiên bản. | Xác định tác vụ và rubric trước khi chạy; dùng câu hỏi tình huống cụ thể, giữ provenance. Bộ nguồn của VNTLQA không đạt cùng cấp chuyên gia mặc nhiên. |
| [2] VLQA (2025, preprint) | Xây dựng dữ liệu legal QA tiếng Việt có gán nhãn, đánh giá retrieval và QA. | Dữ liệu gán nhãn và đánh giá retrieval/QA là nền tảng thực nghiệm. | Định nghĩa riêng nhiệm vụ sinh câu trả lời và căn cứ. Không gọi E4 là retrieval: luật đầu vào được người chuẩn bị sẵn. |
| [3] ViLegalLM (2026, Findings of ACL) | Tiền huấn luyện tiếp ViLegal-BERT 135M và ViLegalQwen base 1.5B/1.7B trên corpus luật 16GB. Tạo thêm TFQA, MCQA, NLI bằng sinh dữ liệu LLM và hard negative mining; đánh giá bốn nhóm downstream task trên mười benchmark. | Tác giả báo cáo kết quả tốt trong nhóm mô hình mở và lợi ích của continual pretraining từ base so với thích nghi từ instruction-tuned. | Cho thấy vai trò của thích nghi miền. VNTLQA bổ sung hai checkpoint ViLegalQwen base thành nhánh riêng (completion, không ép chat). Không quy kết điểm của base là chất lượng instruction following. Có thể nghiên cứu fine-tune riêng sau này. |

**Nguồn/code:** [1](https://arxiv.org/abs/2512.14554), [2](https://arxiv.org/abs/2507.19995), [3](https://aclanthology.org/2026.findings-acl.1801/) — [repository ViLegalLM](https://github.com/ntphuc149/ViLegalLM). Không tự suy ra rằng tất cả dataset của các bài là hỏi đáp giao thông, hoặc cùng một điều kiện test.

### 2.2. Tính thời điểm và liên kết căn cứ

| Nguồn | Bài toán và thực nghiệm | Kết quả được báo cáo | Hàm ý trực tiếp |
|---|---|---|---|
| [4] Vietnamese Legal Ontology (2026, preprint) | Tổ chức liên kết câu hỏi–đáp và tài liệu luật thành knowledge graph; 109.543 cặp hỏi đáp đã công bố; liên kết điều khoản với phiên bản và nguồn. | Trong 78.361 câu trả lời có citation resolve được, 36% viện dẫn luật hiện không còn hiệu lực. Bài cũng chỉ ra vấn đề số hiệu, số điều và phiên bản. | Lưu số hiệu, điều/khoản/điểm, mốc hiệu lực, URL; tránh coi văn bản hết hiệu lực hiện nay là sai tại ngày lịch sử. |
| [5] Asking For An Old Friend (2026, preprint) | 312 cặp statutory QA tiếng Đức được chuyên gia kiểm tra, chia ba loại câu hỏi nhạy thời gian. Đánh giá 5 LLM trong vanilla, web search và hai biến thể retrieval có ràng buộc ngày/phiên bản; dùng judge được đối chiếu với đánh giá chuyên gia. | Vanilla suy giảm mạnh với sửa đổi sau cutoff; RAG đã lọc phiên bản cải thiện, tìm web có kết quả không ổn định ở câu hỏi lịch sử. | Kiểm soát mốc và luật đúng phiên bản; chấm theo evidence, không suy ra mốc pháp lý từ ngày đăng. [5] không dùng IRAC của VNTLQA làm baseline. |
| [6] NitiBench (2025, preprint) | Hai bộ Thai legal QA (luật tài chính phổ thông và tình huống thuế), so sánh RAG và long context, phương án chia đoạn theo điều và liên kết chéo. | Tác giả báo cáo section-based chunking giúp retrieval/end-to-end; long context kém RAG trong điều kiện nghiên cứu. Judge hỗ trợ coverage và contradiction. | Phân biệt retrieval, generation và evaluation. E4 là oracle evidence để tách lỗi thiếu luật khỏi lỗi vận dụng luật. |
| [7] NitiBench+ (2026, preprint v3) | 1.670 mẫu, 17 lĩnh vực, dữ liệu bản án Thái Lan và phiên bản luật theo ngày xét xử. Có thử điều kiện văn bản sai và so sánh model ở chế độ memory, cung cấp các điều luật được viện dẫn và retrieval agent theo luật có hiệu lực. | Bản v3 báo cáo 33 model trên test 500 mẫu. Với các điều kiện nghiên cứu, tác giả nhận thấy dùng văn bản đã sửa đổi ở phiên bản hiện tại hoặc thiếu văn bản bị bãi bỏ có thể làm giảm điểm theo rubric luật Thái Lan; citation F1 không phản ánh đầy đủ thay đổi nội dung quy tắc. | Không giới hạn đánh giá ở việc trùng số điều. Xây nhóm temporal gold, chấm tính đúng phiên bản; dùng E4 như điều kiện evidence hỗ trợ. Không nhận rằng temporal benchmark là ý tưởng chưa từng có. |

### 2.3. LLM-as-a-judge và hiệu chuẩn

Zheng và cộng sự [8] khảo sát mô hình đóng vai trò trọng tài trong đánh giá hội thoại mở và mô tả thiên lệch do vị trí, độ dài, tự ưu ái mô hình cùng họ và giới hạn suy luận. Họ kiểm tra mức đồng thuận với đánh giá của con người; kết quả trên MT-Bench/Chatbot Arena không thể được chuyển trực tiếp thành kỳ vọng độ chính xác trong pháp luật Việt Nam. Nghiên cứu [5] cung cấp ví dụ gần hơn về việc đối chiếu trọng tài với chuyên gia pháp lý trong câu hỏi theo thời điểm.

VNTLQA dự kiến dùng hai trọng tài khác họ generator, chấm độc lập trên cùng câu trả lời, không cung cấp tên mô hình hoặc điều kiện prompt. Sử dụng quy tắc đối chiếu số hiệu–điều, số tiền rõ ràng và độ trùng từ như tín hiệu bổ sung; không coi tín hiệu này là kết luận pháp lý. Hiệu chuẩn trên dev và kiểm tra trên validation trước đánh giá chính. Mức đồng thuận giữa hai judge là chỉ báo ổn định; mức phù hợp với người rà soát mới là một chỉ báo về độ tin cậy đối với rubric. Con người không phải luật sư thì phải mô tả đúng năng lực và giới hạn.

## 3. Research gaps và đóng góp dự kiến

![Bốn điều kiện đánh giá có kiểm soát](assets/02_experimental_design.png)

**Hình 2.** Sơ đồ thiết kế dự kiến. Các khối thể hiện thông tin thêm vào từng điều kiện; E3/E4 sử dụng tập temporal đã phê duyệt, không suy ra từ ngày đăng.

- **Gap 1 — Năng lực hỏi đáp giao thông tiếng Việt trong cùng điều kiện.** [1]–[3] cung cấp benchmark và tài nguyên mô hình luật tiếng Việt. Đề tài tiếp nối bằng một bộ hỏi đáp chuyên miền giao thông từ nguồn công bố, so sánh trực tiếp mô hình trọng số mở và mô tả sai khác theo nguồn, độ dài, thời gian đăng. Không claim benchmark bao quát toàn luật Việt Nam.
- **Gap 2 — Tác động của cấu trúc lập luận.** Dựa trên các nhiệm vụ suy luận trong [1], [2] và cách đánh giá căn cứ trong [6], [7], nhóm kiểm tra IRAC như một biến prompt. Chưa giả định IRAC tốt hơn; cần cùng model, cùng câu và seed, chấm nội dung và lập luận thay vì hình thức.
- **Gap 3 — Mốc pháp lý và evidence.** [4], [5], [7] đã chỉ ra vấn đề temporal. Đề tài điều chỉnh phạm vi về hỏi đáp giao thông đường bộ tiếng Việt, so sánh câu hỏi nguyên văn với mốc đã xác minh và evidence tương ứng. Đây là một kiểm chứng cụ thể ở ngôn ngữ/miền khác, không phải tuyên bố phát minh temporal QA. Đặc biệt tách ngày đăng, ngày sự việc, ngày cần áp dụng luật.
- **Gap 4 — Đánh giá tự động có hiệu chuẩn.** [5], [8] chỉ ra giá trị và giới hạn judge. Nhóm kiểm tra rubric K/P/C/R, hai judge độc lập và tín hiệu đối chiếu tự động trên các mẫu có nhãn người; đánh giá cả bias và coverage; không dùng judge làm nguồn chân lý duy nhất.

![Quy trình chấm và xác minh](assets/03_evaluation_protocol.png)

**Hình 3.** Giao thức dự kiến; chấm silver và gold tách biệt. Chưa có con số kết quả từ workflow này.

## 4. Dự kiến phần Methodology (có thể đưa vào bài sau khi xác nhận)

Bộ dữ liệu gốc được lưu dưới dạng CSV UTF-8 cùng thông tin truy nguồn. Một tệp metadata liên kết trên ID, chuẩn hóa ngày đăng và ghi nhận kết quả audit căn cứ pháp lý. Các mẫu được phân tầng theo nhóm ngày đăng, nguồn và cờ chất lượng căn cứ thành hai tập hiệu chuẩn gồm 50 mẫu mỗi tập và một tập kiểm thử gồm 1.599 mẫu. Thiết kế không sử dụng dữ liệu này để cập nhật trọng số mô hình. Tập temporal được hình thành từ các ứng viên trong từng split thông qua hai lượt rà soát độc lập; mẫu không đủ thông tin về mốc, văn bản hoặc phạm vi áp dụng được ghi nhận là chưa xác định.

Mỗi mô hình được chạy theo prompt và cấu hình đã xác định trên tập hiệu chuẩn. Với câu hỏi gốc, thiết kế E1 và E2 kiểm tra tác động của hướng dẫn IRAC, trong khi E3 và E4 kiểm tra tác động của thông tin thời điểm và evidence. Các so sánh được thực hiện trên cùng ID với cả hai điều kiện có kết quả; coverage và trạng thái lỗi được báo cáo để tránh sai lệch khi loại các lượt chạy thất bại.

Việc đánh giá sử dụng rubric thứ bậc K/P/C/R v2 (0–4, null nếu không đánh giá được) để chấm nội dung, thời điểm, căn cứ và lập luận. Đối với mẫu silver, nội dung và trích dẫn được đánh giá theo tham chiếu công bố chứ không xác nhận pháp lý. Đối với tập gold, mốc và trích đoạn đã rà soát cung cấp căn cứ để chấm temporal. Hai mô hình trọng tài chấm độc lập, với biến thể plain và rule-aided; các tiêu chí chưa đủ bằng chứng được để trống. Độ phù hợp với người rà soát, mức đồng thuận giữa trọng tài và phân tích lỗi được báo cáo cùng điểm số.

**Những mục chưa viết:** kết quả, bảng model ranking, CI thực tế, hallucination rate, phân tích lỗi theo văn bản; chỉ điền sau khi thu thập log thật. Phần “Methodology” trên là mô tả thiết kế dự kiến, khi nộp bài cần đổi thì theo việc đã thực hiện.

## 5. References (đánh số theo thứ tự xuất hiện)

[1] N. T. Dong et al., “VLegal-Bench: Cognitively Grounded Benchmark for Vietnamese Legal Reasoning of Large Language Models,” arXiv:2512.14554, 2025. [Bài báo](https://arxiv.org/abs/2512.14554).

[2] T.-M. Nguyen et al., “VLQA: The First Comprehensive, Large, and High-Quality Vietnamese Dataset for Legal Question Answering,” arXiv:2507.19995, 2025. [Bài báo](https://arxiv.org/abs/2507.19995).

[3] T.-P. Nguyen, Q.-N. Nguyen, and M.-T. Nguyen, “ViLegalLM: Language Models for Vietnamese Legal Text,” in *Findings of ACL 2026*, pp. 36136–36150, 2026, doi: 10.18653/v1/2026.findings-acl.1801. [Bài báo](https://aclanthology.org/2026.findings-acl.1801/).

[4] K.-H. N. Bui and Q. Tran Minh, “Vietnamese Legal Ontology: Every legal answer, traced to the article that grounds it,” arXiv:2611.11426, 2026. [Bài báo](https://arxiv.org/abs/2611.11426).

[5] M. Prior, A. Schultz, and M. Grabmair, “Asking For An Old Friend: Diagnosing and Mitigating Temporal Failure Modes in LLM-based Statutory Question Answering,” arXiv:2605.23497, 2026. [Bài báo](https://arxiv.org/abs/2605.23497).

[6] P. Akarajaradwong et al., “NitiBench: A Comprehensive Studies of LLM Frameworks Capabilities for Thai Legal Question Answering,” arXiv:2502.10868, 2025. [Bài báo](https://arxiv.org/abs/2502.10868).

[7] P. Akarajaradwong, S. Nutanong, and C. Chaksangchaichot, “NitiBench+: A Temporal Thai Legal Question Answering Benchmark Across 17 Domains,” arXiv:2611.03576v3, Nov. 2026. [Bản v3](https://arxiv.org/abs/2611.03576v3).

[8] L. Zheng et al., “Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena,” *NeurIPS 2023, Datasets and Benchmarks*, 2023. [Bài báo](https://arxiv.org/abs/2306.05685).

**Phạm vi đối chiếu tại đợt chuẩn bị workspace:** [1], [2], [4]–[8] kiểm tra abstract/trích đoạn nguồn công bố tương ứng; [3] đối chiếu trang ACL và trích đoạn PDF. Không ghi rằng đã đọc toàn văn tất cả 8 công trình ở đợt này; trước nộp bài cần đối chiếu full text, table, phiên bản và citation. Không gán Scopus quartile cho arXiv preprint. Các con số cụ thể trong bản nháp chỉ dùng thông tin đã đối chiếu. Lưu ý [7] có nhiều revision; dùng v3 công bố 16/11/2026.


### Bổ sung panel model pháp luật Việt Nam (31/12/2026)

- [LawVinaLlama](https://huggingface.co/NLP-SoICT/LawVinaLlama): model card trích dẫn *Optimizing Answer Generator in Vietnamese Legal Question Answering Systems Using Language Models*, DOI [10.1145/3732938](https://doi.org/10.1145/3732938); công bố dữ liệu gồm Q&A TVPL. Nguy cơ trùng VNTLQA cần audit.
- [Vistral-Legal](https://huggingface.co/chillies/vistral-legal-chat-q4): card mô tả QLoRA trên [vn-legal-conversation](https://huggingface.co/datasets/chillies/vn-legal-conversation), phân phối GGUF Q4_K_M. Không xác nhận điểm benchmark của card vì có placeholder.
- [Vietnam-Law-Llama3](https://huggingface.co/phamff/vietnam-law-llama3): card nói fine-tune Llama-3-8B-Instruct, thiếu chi tiết corpus/metrics; tree/weights chưa được xác minh độc lập.
- [ViLegalQwen3-1.7B-Base](https://huggingface.co/ntphuc149/ViLegalQwen3-1.7B-Base), [ViLegalQwen2.5-1.5B-Base](https://huggingface.co/ntphuc149/ViLegalQwen2.5-1.5B-Base): continual pretraining [3], 16 GB corpus luật, context công bố 4.096/2.048; nhánh base completion riêng.

Nguồn mới là model card và phần mô tả repo; chưa tải trọng số hoặc thực nghiệm GPU. Không xem chiến thắng của legal model là hiệu quả fine-tuning thuần túy nếu backbone, quantization, dữ liệu train hoặc token budget khác.

### Cập nhật giao thức đánh giá v2 (01/01/2027)

Tách ROUGE-L, BLEU, BERTScore, citation P/R/F1, monetary P/R/F1, lexical answer coverage và run coverage khỏi điểm LLM Judge. BERTScore dùng encoder đa ngôn ngữ mBERT layer 9 cố định (xem [BERTScore](https://github.com/Tiiiger/bert_score)); câu quá dài để null và báo mẫu số. Các độ đo tự động chỉ phản ánh độ tương đồng/khớp nguồn; rubric K/P/C/R 0–4 đánh giá các khía cạnh chất lượng cần suy luận. Thang này là thiết kế VNTLQA, không khẳng định các bài khảo sát dùng cùng rubric. Đối chiếu agreement với người trên calibration và giữ test độc lập.
