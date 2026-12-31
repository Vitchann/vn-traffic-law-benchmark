"""Tái tạo notebook độc lập cho đúng 13 model và hai judge."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; NB=ROOT/'notebooks'
REG=json.loads((ROOT/'configs'/'models.json').read_text(encoding='utf-8'))
def md(s): return {'cell_type':'markdown','metadata':{},'source':s.splitlines(True)}
def code(s): return {'cell_type':'code','metadata':{},'source':s.splitlines(True),'execution_count':None,'outputs':[]}
def nb(name,cells,gpu=True):
    payload={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}, 'language_info':{'name':'python'},'colab':{'provenance':[]},**({'accelerator':'GPU'} if gpu else {})},'nbformat':4,'nbformat_minor':5}
    for i,c in enumerate(cells): c['id']=f'cell-{i+1:02d}'
    (NB/name).write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
SETUP='''from pathlib import Path
import sys, os, zipfile, json, subprocess, hashlib
try:
    from google.colab import files, drive, userdata
    COLAB = True
except ImportError:
    COLAB = False

# Colab: upload bundle từ máy hoặc điền đường dẫn ZIP trên Drive cá nhân.
BUNDLE_PATH = ""  # ví dụ /content/drive/MyDrive/vntlqa_colab_bundle.zip
USE_DRIVE = True # Khuyến nghị True để giữ checkpoint khi ngắt runtime.
if COLAB:
    if USE_DRIVE or BUNDLE_PATH.startswith("/content/drive/"):
        drive.mount("/content/drive")
    if not BUNDLE_PATH:
        uploaded = files.upload()
        names = [name for name in uploaded if name.endswith(".zip")]
        if len(names) != 1:
            raise ValueError("Upload đúng một vntlqa_colab_bundle.zip, không phải ZIP workspace ngoài.")
        BUNDLE_PATH = str(Path.cwd() / names[0])
        del uploaded
    archive = Path(BUNDLE_PATH)
    archive_hash = hashlib.sha256(archive.read_bytes()).hexdigest()
    ROOT = Path("/content") / ("VNTLQA_" + archive_hash[:12])
    ROOT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if not (ROOT / name).resolve().is_relative_to(ROOT.resolve()):
                raise ValueError("Unsafe ZIP")
        z.extractall(ROOT)
    print("Bundle SHA256:", archive_hash)
else:
    ROOT = next((p for p in [Path.cwd(), *Path.cwd().parents]
                 if (p/"dataset"/"vntlqa.csv").is_file() and (p/"configs").is_dir()), None)
    if ROOT is None:
        raise FileNotFoundError("Mở notebook trong workspace VNTLQA.")
sys.path.insert(0, str(ROOT / "src"))
RUNS = Path("/content/drive/MyDrive/VNTLQA_runs_v3" if COLAB and USE_DRIVE
            else "/content/VNTLQA_runs_v3" if COLAB else ROOT/"results"/"local")
RUNS.mkdir(parents=True, exist_ok=True)
print("ROOT:", ROOT, "| RUNS:", RUNS)
'''
INSTALL='''# Mỗi notebook dùng một GPU runtime mới, không load nhiều model cùng lúc.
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
AUTH='''# Colab Secrets: thêm tên hiển thị bên dưới và bật Notebook access.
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
EXPORT='''# Có thể chạy ô này riêng để xuất cả kết quả dở (sau khi mount/setup).
from vntlqa.runtime import archive_run, export_run
run_path = RUNS / RUN_NAME
assert (run_path/"manifest.json").is_file(), "Chưa có run để tải."
print(export_run(run_path))
zip_path = archive_run(run_path, Path("/content")/(RUN_NAME+".zip") if COLAB else None)
print("ZIP:",zip_path)
if COLAB:
    files.download(str(zip_path))
'''
PREFLIGHT='''from vntlqa.data import load_data, select
q,m,t,manifest = load_data(ROOT)
ids = select(m,t,COHORT,EXPERIMENT,SHARD_ID,SHARD_COUNT)
all_ids = select(m,t,COHORT,EXPERIMENT)
assert ids, "Không có mẫu phù hợp: kiểm tra temporal_review hoặc shard."
print("Tổng cohort:",len(all_ids),"| shard:",len(ids),"| ID ví dụ:",ids[:5])
print("Run:", RUN_NAME)
# Không hiển thị đáp án/căn cứ tham chiếu trong notebook inference.
del q,m,t
'''
RUN='''from vntlqa.inference import run
run_path = run(ROOT,RUNS,RUN_NAME,MODEL_KEY,EXPERIMENT,COHORT,
               shard_id=SHARD_ID,shard_count=SHARD_COUNT,reasoning=REASONING,
               revision=resolved_revision,retry_failed=RETRY_FAILED)
print("Run:",run_path)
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
# Xoá đúng các notebook generic được thay bằng notebook theo model.
for filename in ('00_check_dataset.ipynb','01_direct.ipynb','02_irac.ipynb','03_temporal.ipynb','04_oracle.ipynb','05_reasoning.ipynb','06_llm_judge.ipynb'):
    (NB/filename).unlink(missing_ok=True)
nb('00_check_dataset.ipynb',[md('# 00 — Kiểm tra dữ liệu (CPU)\nKhông tải model, không sửa dữ liệu. Upload bundle chung để xác minh SHA và phân tập.'),code(SETUP),code('''from collections import Counter
from vntlqa.data import load_data, select
q,m,t,manifest=load_data(ROOT)
for cohort in ("smoke","calibration_dev","calibration_validation","calibration_100","test","full","temporal"):
    print(cohort,len(select(m,t,cohort,"E1")))
print("Temporal review:",Counter(x["review_status"] for x in t.values()))
print("Dataset SHA256:",manifest["dataset_sha256"])
''')],gpu=False)
for i,(key,spec) in enumerate(((k,v) for k,v in REG.items() if v.get('panel')=='inference_13'),1):
    intro=f"# {i:02d} — {spec['id']}\n\n{notes[key]}\n\n**Secret:** `{spec['hf_secret']}` ({'cần quyền' if spec.get('token_required') else 'tùy nếu cần'}); **GPU:** L4/A100 ưu tiên; chọn runtime GPU. Chạy smoke 12 trước, không có trọng số trong ZIP."
    settings=f'''# Chỉ sửa các biến điều phối. MODEL_KEY đã cố định theo notebook.
MODEL_KEY = {key!r}
OWNER = "viet"            # đổi tên thành viên: viet, an, binh...
RUN_TAG = "r01"           # đổi nếu thay GPU, config, revision hoặc cần lượt mới
RUN_MODE = "smoke_12"     # smoke_12 | calibration_dev | calibration_validation | calibration_100 | test_1599 | full | temporal_smoke | temporal_calibration_dev | temporal_calibration_validation | temporal
EXPERIMENT = "E1"        # E1 Direct | E2 IRAC | E3 Temporal | E4 Oracle
REASONING = {spec['adapter']=='r1'}
REVISION = None           # commit SHA từ smoke/registry trước đợt chính
SHARD_COUNT = 1           # nếu chia cùng model: 2 cho hai người, 3 cho ba người
SHARD_ID = 0             # mỗi người ID khác, từ 0 đến SHARD_COUNT-1
RETRY_FAILED = False
CONFIRM_FROZEN = False    # True khi prompt/rubric/config đã chốt; cần cho validation/100/test/full
MODE_MAP = {{"smoke_12":"smoke","test_1599":"test","calibration_dev":"calibration_dev",
            "calibration_validation":"calibration_validation","calibration_100":"calibration_100",
            "full":"full","temporal_smoke":"temporal_smoke","temporal":"temporal",
            "temporal_calibration_dev":"temporal_calibration_dev",
            "temporal_calibration_validation":"temporal_calibration_validation"}}
COHORT = MODE_MAP[RUN_MODE]
REQUIRE_PIN = COHORT not in ("smoke","calibration_dev","temporal_smoke","temporal_calibration_dev")
if REQUIRE_PIN and not CONFIRM_FROZEN:
    raise ValueError("Chốt prompt/config trước rồi bật CONFIRM_FROZEN=True. Full chứa cả calibration và test.")
if EXPERIMENT not in ("E1","E2","E3","E4"):
    raise ValueError("Sai điều kiện thực nghiệm.")
RUN_NAME = f"{{OWNER}}_{{MODEL_KEY}}_{{EXPERIMENT}}_{{RUN_MODE}}_{{'reason' if REASONING else 'direct'}}_s{{SHARD_ID}}of{{SHARD_COUNT}}_{{RUN_TAG}}"
'''
    cells=[md(intro),md('## 1. Chọn lần chạy\nMặc định 12 câu cố định. Calibration nên chạy dev 50 trước, validation 50 sau khi chốt. 100/all chỉ khi đã đóng băng; test_1599 là tập đánh giá độc lập.'),code(settings),
           md('## 2. Đọc gói dùng chung và mount Drive\nMỗi tài khoản dùng bản ZIP giống nhau; Drive riêng để tránh hai người ghi cùng file.'),code(SETUP),
           md('## 3. Xác minh tập dữ liệu và shard\nNotebook kiểm tra hash nguồn, không đọc đáp án vào prompt.'),code(PREFLIGHT),
           md('## 4. Cài thư viện và kiểm tra GPU\nNếu thư viện yêu cầu restart, restart rồi chạy lại các cell. PhoGPT và GGUF có môi trường riêng.'),code(INSTALL),
           md('## 5. Secret và checkpoint\nKhông in token. Kiểm tra file repo trước download, pin revision trước chạy chính.'),code(AUTH),
           md('## 6. Sinh câu trả lời\nLoad đúng model, lưu từng ID xuống Drive. Chạy lại cùng run name và môi trường để resume. Đổi RUN_TAG khi môi trường đổi; không tự ghi đè.'),code(RUN),
           md('## 7. Kiểm kê và xuất kết quả\nZIP có JSONL, CSV, manifest, status/coverage. Copy ZIP vào results/incoming của workspace nhóm.'),code(EXPORT)]
    nb(f'{i:02d}_{key}.ipynb',cells)
JUDGE_INPUT='''from vntlqa.runtime import extract_zip
import tempfile
if COLAB and not PREDICTION_PATHS:
    uploaded = files.upload()
    PREDICTION_PATHS = list(uploaded)
    del uploaded
temp = Path(tempfile.mkdtemp(prefix="vntlqa_predictions_"))
pred_files = []
for n,name in enumerate(PREDICTION_PATHS):
    p = Path(name)
    if p.suffix == ".zip":
        pred_files.extend(extract_zip(p,temp/str(n)).rglob("predictions.jsonl"))
    elif p.name=="predictions.jsonl":
        pred_files.append(p)
    else:
        raise ValueError(f"File không phù hợp: {p}")
assert pred_files, "Upload ZIP prediction trước."
print("Prediction files:",len(pred_files))
'''
for i,k in [(90,'gpt_oss_20b'),(91,'aya_32b')]:
    spec=REG[k]
    nb(f'{i}_{k}_judge.ipynb',[md(f'# {i} — Judge {spec["id"]}\nĐộc lập với generator. Dùng A100/VRAM đủ; scope silver không chấm đúng thời điểm. Cần hiệu chuẩn với người. Secret: `{spec["hf_secret"]}`.'),
        md('## 1. Chọn cài đặt chấm'),code(f'''MODEL_KEY = {k!r}
OWNER = "viet"
MODE = "rule"     # plain / rule
SCOPE = "silver"  # silver / gold
RUN_TAG = "smoke_batch1"  # đổi khi thay prediction ZIP, config, GPU
REVISION = None
REQUIRE_PIN = False       # đổi True và pin cho chạy chính
RETRY_FAILED = False
PREDICTION_PATHS = []     # đường dẫn ZIP từ Drive hoặc upload ở cell sau
RUN_NAME = f"{{OWNER}}_{{MODEL_KEY}}_{{MODE}}_{{SCOPE}}_{{RUN_TAG}}"
'''),md('## 2. Kết nối bundle và Drive'),code(SETUP),md('## 3. GPU và cài dependencies'),code(INSTALL),
        md('## 4. Token và revision'),code(AUTH),md('## 5. Đọc predictions của các tài khoản'),code(JUDGE_INPUT),
        md('## 6. Chấm theo rubric chung, ghi checkpoint'),code('''from vntlqa.judge import run
run_path = run(ROOT,RUNS,RUN_NAME,MODEL_KEY,pred_files,MODE,SCOPE,
               revision=resolved_revision,retry_failed=RETRY_FAILED)
print(run_path)
'''),md('## 7. Export ZIP'),code(EXPORT)])
print('Notebooks:',len(list(NB.glob('*.ipynb'))))
