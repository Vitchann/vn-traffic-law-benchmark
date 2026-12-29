import json
import os
import time

import pandas as pd

import shared_config as cfg


def load_data():
    data = pd.read_csv(cfg.DATA_PATH, encoding="utf-8-sig")
    meta = pd.read_csv(cfg.META_PATH, encoding="utf-8-sig")
    assert len(data) == len(meta) == 1763, "Số dòng không khớp 1.763!"
    assert data["Mã"].is_unique and meta["Mã"].is_unique, "Trùng Mã!"
    assert set(data["Mã"]) == set(meta["Mã"]), "Tập Mã không khớp!"
    assert data["Câu hỏi"].notna().all(), "Có câu hỏi bị rỗng!"
    return data, meta


def select_questions(run_mode):
    data, meta = load_data()
    rows = data.merge(meta[["Mã", "in_smoke_12", "in_calibration_100"]], on="Mã")
    if run_mode == "smoke_12":
        return rows[rows["in_smoke_12"] == 1]
    if run_mode == "cal_100":
        return rows[rows["in_calibration_100"] == 1]
    if run_mode == "full":
        return rows
    raise ValueError(f"RUN_MODE không hợp lệ: {run_mode}")


def prediction_path(model_tag, run_mode):
    setting = cfg.SETTING_TAG.lower().replace("-", "_")
    reasoning = cfg.REASONING_MODE.lower()
    return cfg.OUT_DIR / f"infer_{setting}_{reasoning}_{run_mode}_{model_tag}.jsonl"


def read_jsonl(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def load_model(model_id, load_4bit, trust_remote_code=False):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig

    torch.manual_seed(cfg.SEED)
    token = os.getenv("HF_TOKEN")
    if not token:
        try:
            from google.colab import userdata
            token = userdata.get("HF_TOKEN")
        except Exception:
            pass

    options = {"token": token, "trust_remote_code": trust_remote_code}
    model_config = AutoConfig.from_pretrained(model_id, **options)
    architectures = model_config.architectures or []
    model_class = AutoModelForImageTextToText if any(
        name.endswith("ForConditionalGeneration") for name in architectures
    ) else AutoModelForCausalLM
    quantization = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
    ) if load_4bit else None
    tokenizer = AutoTokenizer.from_pretrained(model_id, **options)
    model = model_class.from_pretrained(
        model_id, device_map="auto", torch_dtype=torch.bfloat16,
        quantization_config=quantization, **options,
    ).eval()
    return tokenizer, model


def generate(tokenizer, model, system_prompt, question, max_tokens, do_sample=False):
    import torch

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]
    if getattr(tokenizer, "chat_template", None):
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        prompt = f"{system_prompt}\n\nCâu hỏi: {question}\nTrả lời ({cfg.REASONING_MODE}):"

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    start = time.time()
    with torch.inference_mode():
        output = model.generate(
            **inputs, max_new_tokens=max_tokens, do_sample=do_sample,
            pad_token_id=tokenizer.eos_token_id,
        )
    latency = round(time.time() - start, 2)
    tokens = output[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(tokens, skip_special_tokens=True).strip(), len(tokens) >= max_tokens, latency


def run_inference(model_tag, run_mode=None):
    from tqdm.auto import tqdm

    run_mode = cfg.RUN_MODE if run_mode is None else run_mode
    spec = cfg.MODEL_REGISTRY[model_tag]
    rows = select_questions(run_mode)
    output = prediction_path(model_tag, run_mode)
    output.parent.mkdir(parents=True, exist_ok=True)
    done = {record["Mã"] for record in read_jsonl(output)} if output.exists() else set()
    pending = rows[~rows["Mã"].isin(done)]
    print(f"{model_tag} | {run_mode} | Tổng: {len(rows)} | Còn lại: {len(pending)}")
    if pending.empty:
        return output

    tokenizer, model = load_model(spec["model_id"], spec["load_4bit"], spec["trust_remote_code"])
    with output.open("a", encoding="utf-8") as file:
        for _, row in tqdm(pending.iterrows(), total=len(pending)):
            answer, truncated, latency = generate(
                tokenizer, model, cfg.SYSTEM_PROMPT, str(row["Câu hỏi"]),
                spec["max_new_tokens"], cfg.DO_SAMPLE,
            )
            record = {
                "Mã": row["Mã"], "config_version": cfg.CONFIG_VERSION,
                "setting": cfg.SETTING_TAG, "reasoning_mode": cfg.REASONING_MODE,
                "model_id": spec["model_id"], "model_tag": model_tag,
                "run_mode": run_mode, "answer": answer,
                "is_truncated": truncated, "latency_s": latency,
            }
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
            file.flush()
    return output
