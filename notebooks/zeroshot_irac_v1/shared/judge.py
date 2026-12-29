import json
import re
from pathlib import Path

import pandas as pd

from . import config as cfg
from .inference import generate, load_data, load_model, prediction_path, read_jsonl


def extract_nums(text): return sorted(set(re.findall(r'\b\d{1,3}(?:[.,]\d{3})+\b', str(text))))
def extract_years(text): return sorted({int(y) for y in re.findall(r'\b(19\d{2}|20\d{2})\b', str(text))})
def extract_articles(text): return sorted(set(re.findall(r'\bĐiều\s+\d+[a-zA-Z0-9]*\b', str(text), flags=re.I)))


VALID_MODES = {'aligned_gt', 'modern_shift_valid', 'stale_shift', 'hallucinated_law', 'underspecified_refusal'}
VALID_ALIGN = {'exact', 'partial', 'mismatch', 'unverifiable'}
VALID_GROUND = {'grounded', 'partially_grounded', 'ungrounded_or_fabricated'}
VALID_ERR = {'none', 'modern_law_on_old_case', 'old_law_on_new_case', 'wrong_article_or_clause', 'numeric_mismatch', 'missed_transition', 'hallucinated_citation', 'missing_temporal_context'}

JUDGE_SYSTEM = (
    "Bạn là giám khảo pháp lý độc lập đánh giá câu trả lời IRAC cho luật giao thông Việt Nam "
    f"({cfg.SETTING_TAG}: không RAG, không ngày đăng).\n"
    "YÊU CẦU NGÔN NGỮ: Trường `rationale` BẮT BUỘC viết ngắn gọn, rõ ràng bằng tiếng Việt "
    "(không viết bằng tiếng Anh). Các tên trường JSON và giá trị nhãn enum giữ nguyên như quy định.\n"
    "Chỉ trả về ĐÚNG 1 đối tượng JSON hợp lệ, không thêm lời mở đầu hay giải thích ngoài JSON.\n"
    "Các trường bắt buộc:\n"
    "- K (0|0.5|1), P (0|0.5|1), C (0|0.5|1), R (0|0.5|1)\n"
    "- gt_alignment (exact|partial|mismatch|unverifiable)\n"
    "- temporal_mode (aligned_gt|modern_shift_valid|stale_shift|hallucinated_law|underspecified_refusal)\n"
    "- grounding_status (grounded|partially_grounded|ungrounded_or_fabricated)\n"
    "- transition_handled (true|false|null)\n"
    "- error_type (none|modern_law_on_old_case|old_law_on_new_case|wrong_article_or_clause|"
    "numeric_mismatch|missed_transition|hallucinated_citation|missing_temporal_context)\n"
    "- confidence (0.0..1.0)\n"
    "- needs_human_review (true|false)\n"
    "- rationale (chuỗi tiếng Việt ngắn gọn, tối đa 2-3 câu)."
)

def normalize_score(val):
    try:
        v = float(val)
        return min([0.0, 0.5, 1.0], key=lambda x: abs(x - v))
    except Exception:
        return None

def validate_and_repair(raw: str):
    m = re.search(r'\{.*\}', raw, flags=re.S)
    if not m: return {'parse_error': True, 'needs_human_review': True, 'raw': raw[:300]}
    try: obj = json.loads(m.group(0))
    except Exception: return {'parse_error': True, 'needs_human_review': True, 'raw': raw[:300]}
    if not isinstance(obj, dict):
        return {'parse_error': True, 'needs_human_review': True, 'raw': raw[:300]}
    try:
        confidence = max(0.0, min(1.0, float(obj.get('confidence', 0.5))))
    except (TypeError, ValueError):
        confidence = 0.0
    out = {
        'parse_error': False,
        'K': normalize_score(obj.get('K')), 'P': normalize_score(obj.get('P')),
        'C': normalize_score(obj.get('C')), 'R': normalize_score(obj.get('R')),
        'gt_alignment': obj.get('gt_alignment') if obj.get('gt_alignment') in VALID_ALIGN else 'unverifiable',
        'temporal_mode': obj.get('temporal_mode') if obj.get('temporal_mode') in VALID_MODES else 'hallucinated_law',
        'grounding_status': obj.get('grounding_status') if obj.get('grounding_status') in VALID_GROUND else 'partially_grounded',
        'transition_handled': obj.get('transition_handled') if obj.get('transition_handled') in (True, False, None) else None,
        'error_type': obj.get('error_type') if obj.get('error_type') in VALID_ERR else 'missing_temporal_context',
        'confidence': confidence,
        'needs_human_review': bool(obj.get('needs_human_review', False)),
        'rationale': str(obj.get('rationale', '')).strip()[:400],
    }
    if any(out[key] is None for key in ('K', 'P', 'C', 'R')) or out['temporal_mode'] == 'modern_shift_valid' or out['grounding_status'] == 'ungrounded_or_fabricated' or out['confidence'] < 0.6:
        out['needs_human_review'] = True
    return out

def run_judge(model_tag, run_mode=None, pred_file=None):
    from tqdm.auto import tqdm

    run_mode = cfg.RUN_MODE if run_mode is None else run_mode
    pred_file = Path(pred_file) if pred_file else prediction_path(model_tag, run_mode)
    if not pred_file.is_file():
        raise FileNotFoundError(f"Chạy inference trước hoặc cung cấp file JSONL: {pred_file}")
    predictions = read_jsonl(pred_file)
    if not predictions:
        raise ValueError("File inference không có kết quả.")
    if any(record.get("model_tag") != model_tag or record.get("run_mode") != run_mode for record in predictions):
        raise ValueError("MODEL_TAG hoặc RUN_MODE không khớp với file kết quả inference.")

    data, meta = load_data()
    rows = pd.DataFrame(predictions).merge(
        data[["Mã", "Câu hỏi", "Câu trả lời", "Căn cứ pháp lý"]], on="Mã", validate="one_to_one"
    ).merge(meta[["Mã", "Nhóm thời gian", "date_citation_flag"]], on="Mã", validate="one_to_one")
    if len(rows) != len(predictions):
        raise ValueError("Có mã dự đoán không tồn tại trong dataset.")

    cfg.JUDGE_OUT.mkdir(parents=True, exist_ok=True)
    output = cfg.JUDGE_OUT / f"judged_{prediction_path(model_tag, run_mode).stem}_{cfg.JUDGE_TAG}.jsonl"
    tokenizer, model = load_model(cfg.JUDGE_ID, cfg.JUDGE_LOAD_4BIT)
    with output.open("w", encoding="utf-8") as file:
        for _, row in tqdm(rows.iterrows(), total=len(rows)):
            gt_years = extract_years(row["Căn cứ pháp lý"])
            pred_years = extract_years(row["answer"])
            gt_articles = extract_articles(row["Căn cứ pháp lý"])
            pred_articles = extract_articles(row["answer"])
            gt_fines = extract_nums(row["Câu trả lời"])
            pred_fines = extract_nums(row["answer"])
            year_overlap = bool(set(gt_years) & set(pred_years))
            article_overlap = bool(set(gt_articles) & set(pred_articles))
            fine_overlap = bool(set(gt_fines) & set(pred_fines))
            user_msg = (
                f"[Câu hỏi]\n{row['Câu hỏi']}\n\n"
                f"[Đáp án chuẩn gốc — Căn cứ: {row['Căn cứ pháp lý']}]\n{row['Câu trả lời']}\n\n"
                f"[Câu trả lời mô hình (IRAC)]\n{row['answer']}\n\n"
                f"[Tầng A] Năm GT: {gt_years} | Năm mô hình: {pred_years} (overlap={year_overlap}) | "
                f"Điều GT: {gt_articles[:5]} | Điều mô hình: {pred_articles[:5]} (overlap={article_overlap}) | "
                f"Tiền GT: {gt_fines[:5]} | Tiền mô hình: {pred_fines[:5]} (overlap={fine_overlap})"
            )
            raw, _, _ = generate(tokenizer, model, JUDGE_SYSTEM, user_msg, cfg.JUDGE_MAX_TOKENS)
            score = validate_and_repair(raw)
            score.update({
                "Mã": row["Mã"], "config_version": cfg.CONFIG_VERSION,
                "setting": cfg.SETTING_TAG, "reasoning_mode": cfg.REASONING_MODE,
                "model_tag": model_tag, "run_mode": run_mode,
                "source_config_version": row.get("config_version"),
                "Nhóm thời gian": row["Nhóm thời gian"], "date_citation_flag": row["date_citation_flag"],
                "tier_a_year_overlap": year_overlap, "tier_a_article_overlap": article_overlap,
                "tier_a_fine_overlap": fine_overlap,
            })
            file.write(json.dumps(score, ensure_ascii=False) + "\n")
            file.flush()
    return output
