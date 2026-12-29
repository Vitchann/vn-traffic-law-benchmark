# Cấu hình dùng chung cho toàn bộ notebook ZeroShot-IRAC.
from pathlib import Path

SETTING_TAG = "ZeroShot-IRAC"
SETTING_SLUG = SETTING_TAG.lower().replace("-", "_")
CONFIG_VERSION = f"{SETTING_SLUG}_v1"

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
DATA_PATH = DATA_DIR / "vn_traffic_law_qa_v1.csv"
META_PATH = DATA_DIR / "vn_traffic_law_qa_v1_metadata.csv"
OUT_DIR = REPO_ROOT / f"outputs_{SETTING_SLUG}"
JUDGE_OUT = REPO_ROOT / f"judged_{SETTING_SLUG}"

REASONING_MODE = "IRAC"         # "IRAC" (chuẩn chung)
RUN_MODE       = "smoke_12"     # "smoke_12" | "cal_100" | "full"
TEMPERATURE    = 0.0
DO_SAMPLE      = False
SEED           = 42
MAX_NEW_TOKENS_DEFAULT   = 1536
MAX_NEW_TOKENS_REASONING = 2048

SYSTEM_PROMPT = (
    "Bạn là chuyên gia tư vấn pháp luật giao thông đường bộ Việt Nam. "
    "YÊU CẦU NGÔN NGỮ: Toàn bộ câu trả lời (kể cả phần suy luận nếu có) BẮT BUỘC viết hoàn toàn bằng tiếng Việt, "
    "không dùng tiếng Anh.\n"
    "Hãy trả lời câu hỏi theo cấu trúc lập luận pháp lý IRAC (không dùng RAG, không tự bịa ngày đăng):\n"
    "1. Vấn đề pháp lý (Issue): Xác định hành vi, chủ thể, đối tượng/phương tiện và câu hỏi cốt lõi.\n"
    "2. Quy định và phiên bản (Rule): Nêu tên văn bản, năm ban hành, điều/khoản/điểm liên quan; "
    "nếu câu hỏi không ghi ngày, nêu rõ giả định về mốc hiệu lực và lưu ý quy định chuyển tiếp (nếu có).\n"
    "3. Áp dụng (Application): Đối chiếu tình tiết thực tế với quy định, mức phạt/điểm trừ/thời hạn tước bằng hoặc ngoại lệ.\n"
    "4. Kết luận (Conclusion): Chốt câu trả lời ngắn gọn, rõ ràng ở cuối."
)

MODEL_REGISTRY = {
    "M_Qwen3-4B":          {"model_id": "Qwen/Qwen3-4B",                        "load_4bit": False, "trust_remote_code": False, "max_new_tokens": 1536},
    "M_Qwen2.5-7B":        {"model_id": "Qwen/Qwen2.5-7B-Instruct",             "load_4bit": False, "trust_remote_code": False, "max_new_tokens": 1536},
    "M_Gemma3-4B-it":      {"model_id": "google/gemma-3-4b-it",                 "load_4bit": False, "trust_remote_code": False, "max_new_tokens": 1536},
    "M_Gemma4-12B-it":     {"model_id": "google/gemma-4-12b-it",                "load_4bit": True,  "trust_remote_code": False, "max_new_tokens": 1536},
    "M_Qwen3-8B":          {"model_id": "Qwen/Qwen3-8B",                        "load_4bit": False, "trust_remote_code": False, "max_new_tokens": 1536},
    "M_Qwen3-14B":         {"model_id": "Qwen/Qwen3-14B",                       "load_4bit": True,  "trust_remote_code": False, "max_new_tokens": 1536},
    "M_Llama3.1-8B":       {"model_id": "meta-llama/Llama-3.1-8B-Instruct",     "load_4bit": False, "trust_remote_code": False, "max_new_tokens": 1536},
    "M_SeaLLMs-v3-7B":     {"model_id": "SeaLLMs/SeaLLMs-v3-7B-Chat",           "load_4bit": False, "trust_remote_code": False, "max_new_tokens": 1536},
    "M_Vistral-7B-Chat":   {"model_id": "Viet-Mistral/Vistral-7B-Chat",         "load_4bit": False, "trust_remote_code": False, "max_new_tokens": 1536},
    "M_VinaLLaMA-7B":      {"model_id": "vilm/vinallama-7b-chat",               "load_4bit": False, "trust_remote_code": False, "max_new_tokens": 1536},
    "M_PhoGPT-4B-Chat":    {"model_id": "vinai/PhoGPT-4B-Chat",                 "load_4bit": False, "trust_remote_code": True,  "max_new_tokens": 1536},
    "M_Sailor2-8B-Chat":   {"model_id": "sail/Sailor2-8B-Chat",                 "load_4bit": False, "trust_remote_code": False, "max_new_tokens": 1536},
    "M_R1-Distill-Qwen-14B":{"model_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B","load_4bit": True,"trust_remote_code": False,"max_new_tokens": 2048},
    "M_Gemma3-27B-it":     {"model_id": "google/gemma-3-27b-it",                "load_4bit": True,  "trust_remote_code": False, "max_new_tokens": 1536},
}

JUDGE_ID = "Qwen/Qwen3-32B"
JUDGE_TAG = "J_Qwen3-32B"
JUDGE_LOAD_4BIT = True
JUDGE_MAX_TOKENS = 900
