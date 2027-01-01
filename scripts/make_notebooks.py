"""Tái tạo notebook độc lập cho đúng 13 model và hai judge."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; NB=ROOT/'notebooks'/'smoke_test'
REG=json.loads((ROOT/'configs'/'models.json').read_text(encoding='utf-8'))
def md(s): return {'cell_type':'markdown','metadata':{},'source':s.splitlines(True)}
def code(s): return {'cell_type':'code','metadata':{},'source':s.splitlines(True),'execution_count':None,'outputs':[]}
def nb(name,cells,gpu=True):
    payload={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}, 'language_info':{'name':'python'},'colab':{'provenance':[]},**({'accelerator':'GPU'} if gpu else {})},'nbformat':4,'nbformat_minor':5}
    for i,c in enumerate(cells): c['id']=f'cell-{i+1:02d}'
    (NB/name).write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
CHECK_SETUP = '''from pathlib import Path
import sys, os, zipfile, json, subprocess, hashlib, tempfile
import requests
try:
    from google.colab import drive, userdata
    COLAB = True
except ImportError:
    COLAB = False

REPO = "Vitchann/vn-traffic-law-benchmark"
COMMIT_SHA = "b5ef854e1af5d7ad8d2cf2ae8d7ef410de97cc7e"
BUNDLE_NAME = "vntlqa-colab-bundle.zip"
BUNDLE_PATH = f"notebooks/smoke_test/{BUNDLE_NAME}"
BUNDLE_SHA256 = "7f49ed4b7ab34a95ff03e7239c180cc081a596db16587c751d07d9c0afa08501"
USE_DRIVE = True
_bundle_tmp = tempfile.TemporaryDirectory(prefix="vntlqa_", dir="/content" if COLAB else None)
cache = Path(_bundle_tmp.name)
archive = cache / BUNDLE_NAME
url = f"https://raw.githubusercontent.com/{REPO}/{COMMIT_SHA}/{BUNDLE_PATH}"
response = requests.get(url, timeout=120)
if response.status_code in (401, 403, 404):
    token = None
    if COLAB:
        try:
            token = userdata.get("GH_TOKEN")
        except Exception:
            pass
    else:
        token = os.environ.get("GH_TOKEN")
    if not token:
        raise RuntimeError("GitHub bundle unavailable. For a private repository, enable GH_TOKEN in Colab Secrets.")
    api = f"https://api.github.com/repos/{REPO}/contents/{BUNDLE_PATH}"
    try:
        response = requests.get(api, params={"ref": COMMIT_SHA},
                                headers={"Authorization": f"Bearer {token}",
                                         "Accept": "application/vnd.github.raw+json"}, timeout=120)
    finally:
        del token
response.raise_for_status()
archive.write_bytes(response.content)
del response
archive_hash = hashlib.sha256(archive.read_bytes()).hexdigest()
assert archive_hash == BUNDLE_SHA256, "Bundle SHA256 mismatch."
ROOT = cache / "runtime"
ROOT.mkdir()
with zipfile.ZipFile(archive) as z:
    for name in z.namelist():
        if not (ROOT / name).resolve().is_relative_to(ROOT.resolve()):
            raise ValueError("Unsafe ZIP")
    z.extractall(ROOT)
assert (ROOT / "configs/models.json").is_file()
assert (ROOT / "src/vntlqa/inference.py").is_file()
sys.path.insert(0, str(ROOT / "src"))
print("Git commit:", COMMIT_SHA, "| Bundle SHA256:", archive_hash)
'''
SETUP = CHECK_SETUP + '''if COLAB and USE_DRIVE:
    drive.mount("/content/drive")
RUNS = Path("/content/drive/MyDrive/VNTLQA_runs_v3" if COLAB and USE_DRIVE
            else "/content/VNTLQA_runs_v3" if COLAB else Path.cwd() / "results/local")
RUNS.mkdir(parents=True, exist_ok=True)
print("ROOT:", ROOT, "| RUNS:", RUNS)
'''
INSTALL = '''# Mỗi notebook dùng một GPU runtime mới, không load nhiều model cùng lúc.
registry = json.loads((ROOT/"configs"/"models.json").read_text(encoding="utf-8"))
spec = registry[MODEL_KEY]
requirements = ROOT / ("requirements-" + spec["environment"] + ".txt")
if COLAB:
    subprocess.run(["nvidia-smi"], check=True)
    env = os.environ.copy()
    cmd = [sys.executable, "-m", "pip", "install", "-q", "-r", str(requirements)]
    if spec["environment"] == "gguf":
        # Default CUDA wheel; nếu không phù hợp, đổi True rồi chạy runtime mới.
        GGUF_BUILD_FROM_SOURCE = False
        if GGUF_BUILD_FROM_SOURCE:
            env["CMAKE_ARGS"] = "-DGGML_CUDA=ON"
            cmd += ["--no-binary=llama-cpp-python", "--no-cache-dir", "--force-reinstall"]
        else:
            cmd += ["--extra-index-url", "https://abetlen.github.io/llama-cpp-python/whl/cu125",
                    "--only-binary=llama-cpp-python"]
    subprocess.check_call(cmd, env=env)
else:
    print("Cài môi trường tương ứng:", requirements)
import torch
assert torch.cuda.is_available(), "Runtime > Change runtime type > GPU."
print(torch.cuda.get_device_name(0), torch.__version__, "| VRAM GB:",
      round(torch.cuda.get_device_properties(0).total_memory/2**30,1))
if spec["environment"] == "gguf":
    import llama_cpp
    assert llama_cpp.llama_supports_gpu_offload(), "Cần bản llama-cpp-python CUDA; không dùng CPU fallback."
'''
AUTH = '''# Colab Secrets: thêm tên hiển thị bên dưới và bật Notebook access.
# Dùng token Read của tài khoản HF đã được cấp quyền, không paste vào code.
secret_name = spec["hf_secret"]
if COLAB:
    for name in (secret_name, "HF_TOKEN"):
        os.environ.pop(name, None)
    for name in (secret_name, "HF_TOKEN"):
        try:
            token = userdata.get(name)
        except Exception:
            token = None
        if token:
            os.environ[secret_name] = token
            del token
            break
        del token
if spec.get("token_required") and not (os.environ.get(secret_name) or os.environ.get("HF_TOKEN")):
    raise RuntimeError("Cần secret " + secret_name + " và quyền truy cập model: https://huggingface.co/" + spec["id"])
print("Secret:", secret_name, "| bắt buộc dự kiến:", spec.get("token_required",False))
print("Checkpoint:", spec["id"])
from vntlqa.model import revision_of
locked = REVISION or spec.get("revision")
if REQUIRE_PIN and not locked:
    raise ValueError("Đợt chính cần pin revision: lấy SHA từ smoke hoặc registry chung, điền REVISION.")
resolved_revision = revision_of(dict(spec, **({"revision":locked} if locked else {})))
print("Revision đã resolve:", resolved_revision)
'''
PREFLIGHT = '''from vntlqa.data import load_data, select
q,m,t,manifest = load_data(ROOT)
ids = select(m,t,COHORT,EXPERIMENT,SHARD_ID,SHARD_COUNT)
all_ids = select(m,t,COHORT,EXPERIMENT)
assert ids, "Không có mẫu phù hợp: kiểm tra temporal_review hoặc shard."
print("Tổng cohort:",len(all_ids),"| shard:",len(ids),"| ID ví dụ:",ids[:5])
print("Run:", RUN_NAME)
# Không hiển thị đáp án/căn cứ tham chiếu trong notebook inference.
del q,m,t
'''
RUN = '''from vntlqa.inference import run
run_path = run(ROOT,RUNS,RUN_NAME,MODEL_KEY,EXPERIMENT,COHORT,
               shard_id=SHARD_ID,shard_count=SHARD_COUNT,reasoning=REASONING,
               revision=resolved_revision,retry_failed=RETRY_FAILED)
print("Run:",run_path)
from vntlqa.runtime import export_run
print(export_run(run_path))
'''
EXPORT = '''from vntlqa.runtime import export_run
run_path = RUNS / RUN_NAME
assert (run_path / "manifest.json").is_file(), "Run not found."
print(export_run(run_path))
for name in ("predictions.csv", "predictions.jsonl", "manifest.json"):
    print(run_path / name)
'''
JUDGE_INPUT = '''from vntlqa.runtime import extract_zip
# Select existing prediction results on Drive. Explicit paths override the default.
run_mode_name = {"smoke_12": "smoke12", "test_1599": "test1599"}.get(RUN_MODE, RUN_MODE)
if not PREDICTION_PATHS:
    PREDICTION_PATHS = sorted(RUNS.glob(f"*_{EXPERIMENT}_{run_mode_name}_{RUN_TAG}/predictions.jsonl"))
    PREDICTION_PATHS += sorted(RUNS.glob(f"*_{EXPERIMENT}_{run_mode_name}_reason*_{RUN_TAG}/predictions.jsonl"))
    PREDICTION_PATHS += sorted(RUNS.glob(f"*_{EXPERIMENT}_{run_mode_name}_s*_{RUN_TAG}/predictions.jsonl"))
_temp_predictions = tempfile.TemporaryDirectory(prefix="vntlqa_predictions_")
temp = Path(_temp_predictions.name)
pred_files = []
for n, name in enumerate(PREDICTION_PATHS):
    p = Path(name)
    if p.suffix == ".zip":
        pred_files.extend(extract_zip(p, temp / str(n)).rglob("predictions.jsonl"))
    elif p.name == "predictions.jsonl" and p.is_file():
        pred_files.append(p)
    else:
        raise ValueError(f"Invalid prediction path: {p}")
assert pred_files, "Set PREDICTION_PATHS to existing prediction JSONL files or ZIPs."
print("Prediction files:", len(pred_files))
'''
JUDGE_RUN = '''from vntlqa.judge import run
run_path = run(ROOT,RUNS,RUN_NAME,MODEL_KEY,pred_files,MODE,SCOPE,
               revision=resolved_revision,retry_failed=RETRY_FAILED)
print(run_path)
from vntlqa.runtime import export_run
print(export_run(run_path))
'''
JUDGE_EXPORT = '''from vntlqa.runtime import export_run
run_path = RUNS / RUN_NAME
assert (run_path / "manifest.json").is_file(), "Run not found."
print(export_run(run_path))
for name in ("judgments.csv", "judgments.jsonl", "manifest.json"):
    print(run_path / name)
'''
CHECK = '''from collections import Counter
from vntlqa.data import load_data, select
q,m,t,manifest=load_data(ROOT)
for cohort in ("smoke","calibration_dev","calibration_validation","calibration_100","test","full","temporal"):
    print(cohort,len(select(m,t,cohort,"E1")))
print("Temporal review:",Counter(x["review_status"] for x in t.values()))
print("Dataset SHA256:",manifest["dataset_sha256"])
'''
SETTINGS = '''# Chỉ sửa các biến điều phối. MODEL_KEY đã cố định theo notebook.
MODEL_KEY = 'qwen3_4b'
RUN_TAG = "r01"           # đổi nếu thay GPU, config, revision hoặc cần lượt mới
RUN_MODE = "smoke_12"     # smoke_12 | calibration_dev | calibration_validation | calibration_100 | test_1599 | full | temporal_smoke | temporal_calibration_dev | temporal_calibration_validation | temporal
EXPERIMENT = "E1"        # E1 Direct | E2 IRAC | E3 Temporal | E4 Oracle
REASONING = False
REVISION = None           # commit SHA từ smoke/registry trước đợt chính
SHARD_COUNT = 1           # nếu chia cùng model: 2 cho hai người, 3 cho ba người
SHARD_ID = 0             # mỗi người ID khác, từ 0 đến SHARD_COUNT-1
RETRY_FAILED = False
CONFIRM_FROZEN = False    # True khi prompt/rubric/config đã chốt; cần cho validation/100/test/full
MODE_MAP = {"smoke_12":"smoke","test_1599":"test","calibration_dev":"calibration_dev",
            "calibration_validation":"calibration_validation","calibration_100":"calibration_100",
            "full":"full","temporal_smoke":"temporal_smoke","temporal":"temporal",
            "temporal_calibration_dev":"temporal_calibration_dev",
            "temporal_calibration_validation":"temporal_calibration_validation"}
COHORT = MODE_MAP[RUN_MODE]
REQUIRE_PIN = COHORT not in ("smoke","calibration_dev","temporal_smoke","temporal_calibration_dev")
if REQUIRE_PIN and not CONFIRM_FROZEN:
    raise ValueError("Chốt prompt/config trước rồi bật CONFIRM_FROZEN=True. Full chứa cả calibration và test.")
if EXPERIMENT not in ("E1","E2","E3","E4"):
    raise ValueError("Sai điều kiện thực nghiệm.")
run_mode_name = {"smoke_12": "smoke12", "test_1599": "test1599"}.get(RUN_MODE, RUN_MODE)
reason_suffix = "_reason" if REASONING else ""
shard_suffix = f"_s{SHARD_ID}of{SHARD_COUNT}" if SHARD_COUNT > 1 else ""
RUN_NAME = f"{MODEL_KEY}_{EXPERIMENT}_{run_mode_name}{reason_suffix}{shard_suffix}_{RUN_TAG}"
'''
JUDGE_SETTINGS = '''MODEL_KEY = 'gpt_oss_20b'
MODE = "rule"     # plain / rule
SCOPE = "silver"  # silver / gold
RUN_TAG = "r01"  # đổi khi thay prediction ZIP, config, GPU
REVISION = None
REQUIRE_PIN = False       # đổi True và pin cho chạy chính
RETRY_FAILED = False
RUN_MODE = "smoke_12"
EXPERIMENT = "E1"
PREDICTION_PATHS = []  # existing prediction JSONL or ZIP paths
RUN_NAME = f"{MODEL_KEY}_{MODE}_{SCOPE}_{RUN_TAG}"
'''
notes={
 'qwen3_4b':'Baseline nhỏ. Thinking tắt mặc định; có thể bật nhánh reasoning riêng.',
 'qwen3_8b':'Đối chiếu quy mô với Qwen3-4B. Thinking tắt mặc định.',
 'gemma3_4b':'Model Gemma đa phương thức, dùng processor với input chỉ văn bản. Cần chấp nhận điều khoản HF.',
 'llama31_8b':'Llama instruction; cần quyền trên Hugging Face.',
 'mistral_7b':'Baseline quốc tế. So sánh với Vistral chỉ mang tính mô tả nếu khác backbone revision.',
 'deepseek_r1_7b':'R1 distilled, không phải R1 nguyên bản; luôn bật reasoning, ngân sách 4.096 token, tách kết quả nếu không có final.',
 'phogpt_4b':'PhoGPT dùng template tác giả và remote code. Dùng environment legacy riêng, FP16/BF16 không NF4; phải review remote code & smoke.',
 'vistral_7b':'Model chuyên tiếng Việt, gated; baseline đối chiếu Vistral-Legal.',
 'lawvinallama':'Legal QA 7B; nguồn train có Q&A từ Thư Viện Pháp Luật, phải kiểm tra overlap. Prompt dạng completion; giới hạn riêng.',
 'vistral_legal':'GGUF Q4_K_M, llama.cpp GPU; đã có quantization, không quant NF4 lần nữa. Ngoại lệ backend/precision cần công bố.',
 'vietnam_law_llama3':'Model card dùng Hỏi/Đáp. Repo đã xác định, danh sách weights chưa xác minh; preflight dừng nếu thiếu checkpoint đầy đủ. Không thay model ngầm.',
 'vilegal_qwen3':'Base model CPT, không chat/instruction. Dùng completion; trần 512 token, context khai báo 4096. Báo cáo riêng.',
 'vilegal_qwen25':'Base model CPT, không chat/instruction. Dùng completion; trần 512 token, context khai báo 2048. Báo cáo riêng.'
}

NB.mkdir(parents=True, exist_ok=True)
nb('00_check.ipynb', [md('# 00 - Dataset check (CPU)\nDownload the pinned GitHub bundle and verify dataset splits.'), code(CHECK_SETUP), code(CHECK)], gpu=False)
filenames = ['01_qwen3_4b', '02_qwen3_8b', '03_gemma3_4b', '04_llama31_8b', '05_mistral_7b', '06_deepseek_r1', '07_phogpt_4b', '08_vistral_7b', '09_lawvina', '10_vistral_legal', '11_law_llama3', '12_vilegal_q3', '13_vilegal_q25']
for filename, (key, spec) in zip(filenames, ((k,v) for k,v in REG.items() if v.get('panel')=='inference_13'), strict=True):
    settings = SETTINGS.replace("MODEL_KEY = 'qwen3_4b'", f"MODEL_KEY = {key!r}").replace('REASONING = False', f"REASONING = {spec['adapter']=='r1'}")
    intro = f"# {filename[:2]} - {spec['id']}\n{notes[key]}\nSecret: `{spec['hf_secret']}`. GPU runtime."
    nb(filename+'.ipynb', [md(intro), md('## 1. Run settings'), code(settings), md('## 2. Download pinned bundle and mount Drive'), code(SETUP), md('## 3. Dataset and shard'), code(PREFLIGHT), md('## 4. Dependencies and GPU'), code(INSTALL), md('## 5. Secret and revision'), code(AUTH), md('## 6. Inference'), code(RUN), md('## 7. Export three result files'), code(EXPORT)])
for filename, key in [('90_judge_gptoss','gpt_oss_20b'),('91_judge_aya','aya_32b')]:
    spec = REG[key]
    settings = JUDGE_SETTINGS.replace("MODEL_KEY = 'gpt_oss_20b'", f"MODEL_KEY = {key!r}")
    nb(filename+'.ipynb', [md(f"# {filename[:2]} - Judge {spec['id']}\nSecret: `{spec['hf_secret']}`. GPU runtime."), md('## 1. Judge settings'), code(settings), md('## 2. Download pinned bundle and mount Drive'), code(SETUP), md('## 3. Dependencies and GPU'), code(INSTALL), md('## 4. Secret and revision'), code(AUTH), md('## 5. Prediction inputs'), code(JUDGE_INPUT), md('## 6. Judge'), code(JUDGE_RUN), md('## 7. Export three result files'), code(JUDGE_EXPORT)])
print('Notebooks:', len(list(NB.glob('*.ipynb'))))
