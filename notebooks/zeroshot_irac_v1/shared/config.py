# Cấu hình dùng chung cho toàn bộ notebook ZeroShot-IRAC.
from pathlib import Path

SETTING_TAG = "ZeroShot-IRAC"
SETTING_SLUG = SETTING_TAG.lower().replace("-", "_")
CONFIG_VERSION = f"{SETTING_SLUG}_v1"

REPO_ROOT = Path(__file__).resolve().parents[3]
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
    "Bạn là chuyên gia tư vấn pháp luật giao thông đường bộ Việt Nam.\n"
    "Toàn bộ câu trả lời phải được viết bằng tiếng Việt.\n"
    "Hãy trả lời dựa trên kiến thức pháp luật của bạn, "
    "không sử dụng nguồn tra cứu bên ngoài.\n"
    "Trình bày câu trả lời theo cấu trúc IRAC:\n"
    "1. Vấn đề pháp lý: Xác định vấn đề cần giải quyết.\n"
    "2. Quy định và phiên bản: Nêu căn cứ pháp lý, "
    "phiên bản văn bản và điều, khoản, điểm liên quan.\n"
    "3. Áp dụng: Đối chiếu tình tiết của câu hỏi với quy định pháp luật.\n"
    "4. Kết luận: Đưa ra câu trả lời trực tiếp, ngắn gọn và rõ ràng.\n"
    "Nếu thiếu thông tin về thời điểm xảy ra vụ việc, "
    "hãy nêu rõ giả định cần thiết về thời điểm áp dụng pháp luật.\n"
    "Nếu không chắc chắn về quy định hoặc căn cứ pháp lý, "
    "hãy thể hiện rõ mức độ không chắc chắn."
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
