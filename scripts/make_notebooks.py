"""Notebook code shares src and configs; regenerate with this script."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def md(s): return {'cell_type':'markdown','metadata':{},'source':s.splitlines(True)}
def code(s): return {'cell_type':'code','metadata':{},'source':s.splitlines(True),'execution_count':None,'outputs':[]}
SETUP='''from pathlib import Path
import sys, os, zipfile, json, subprocess, hashlib
try:
    from google.colab import files, drive, userdata
    COLAB = True
except ImportError:
    COLAB = False

# Nếu chạy tại VSCode: tìm root chứa dataset/ + configs/ + src/.
# Colab: upload vntlqa_colab_bundle.zip từ máy, hoặc điền đường dẫn Drive.
BUNDLE_PATH = ""            # ví dụ /content/drive/MyDrive/vntlqa_colab_bundle.zip
USE_DRIVE = True            # lưu checkpoint trên Drive của tài khoản đang chạy
if COLAB:
    if USE_DRIVE or BUNDLE_PATH.startswith("/content/drive/"):
        drive.mount("/content/drive")
    if not BUNDLE_PATH:
        uploaded = files.upload()
        names = [name for name in uploaded if name.endswith(".zip")]
        if len(names) != 1:
            raise ValueError("Hãy upload đúng một vntlqa_colab_bundle.zip")
        BUNDLE_PATH = str(Path.cwd() / names[0])
    archive = Path(BUNDLE_PATH)
    archive_hash = hashlib.sha256(archive.read_bytes()).hexdigest()[:12]
    ROOT = Path("/content") / ("VNTLQA_" + archive_hash)
    ROOT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if not (ROOT / name).resolve().is_relative_to(ROOT.resolve()):
                raise ValueError("Unsafe ZIP")
        z.extractall(ROOT)
else:
    ROOT = next((p for p in [Path.cwd(), *Path.cwd().parents]
                 if (p/"dataset"/"vntlqa.csv").is_file() and (p/"configs").is_dir()), None)
    if ROOT is None:
        raise FileNotFoundError("Mở notebook trong workspace VNTLQA.")
sys.path.insert(0, str(ROOT / "src"))
RUNS = Path("/content/drive/MyDrive/VNTLQA_runs" if COLAB and USE_DRIVE
            else "/content/VNTLQA_runs" if COLAB else ROOT/"results"/"local")
RUNS.mkdir(parents=True, exist_ok=True)
print("ROOT:", ROOT, "\\nRUNS:", RUNS)
'''
INSTALL='''# Cài môi trường tương ứng với model. Mỗi model nên chạy ở runtime GPU mới.
registry = json.loads((ROOT/"configs"/"models.json").read_text(encoding="utf-8"))
spec = registry[MODEL_KEY]
requirements = ROOT / ("requirements-" + spec["environment"] + ".txt")
if COLAB:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-r", str(requirements)])
    # HF token (nếu model yêu cầu): Colab Secrets, tên HF_TOKEN.
    try:
        token = userdata.get("HF_TOKEN")
        if token:
            os.environ["HF_TOKEN"] = token
        del token
    except Exception:
        pass
else:
    print("Cài bằng terminal trong .venv phù hợp: pip install -r", requirements)
import torch
assert torch.cuda.is_available(), "Chọn Runtime > Change runtime type > GPU."
print(torch.cuda.get_device_name(0), torch.__version__)
print("Model:", spec["id"], "| Revision:", spec.get("revision", "main (chưa pin)"))
'''
EXPORT='''# Tải ZIP kết quả (kể cả chạy dở nếu đã có manifest).
from vntlqa.runtime import archive_run
run_path = RUNS / RUN_NAME
assert (run_path/"manifest.json").is_file(), "Chưa có kết quả để tải."
zip_path = archive_run(run_path, Path("/content")/(RUN_NAME+".zip") if COLAB else None)
print(zip_path)
if COLAB:
    files.download(str(zip_path))
'''
def nb(name,cells):
    payload={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}, 'language_info':{'name':'python','version':'3.12'},'colab':{'provenance':[]}},'nbformat':4,'nbformat_minor':5}
    for i,c in enumerate(cells): c['id']=f'cell-{i+1:02d}'
    (ROOT/'notebooks'/name).write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
nb('00_check_dataset.ipynb',[md('# 00 – Kiểm kê và xác minh bộ dữ liệu\nChạy trước các notebook GPU. Không sửa dữ liệu.'),code(SETUP),code('''from collections import Counter
from vntlqa.data import load_data, select
q,m,t,manifest = load_data(ROOT)
print(json.dumps(manifest,ensure_ascii=False,indent=2))
print("Temporal review:", Counter(x["review_status"] for x in t.values()))
for cohort in ("smoke","calibration_dev","calibration_validation","test","temporal"):
    print(cohort,len(select(m,t,cohort,"E1")))
''')])
for num,exp,title in [('01','E1','Zero-shot trực tiếp'),('02','E2','Zero-shot IRAC'),('03','E3','Mốc thời gian đã xác minh'),('04','E4','Mốc thời gian + oracle evidence'),('05','E1','Thử nghiệm reasoning bổ sung')]:
    temporal=exp in ('E3','E4'); reasoning=num=='05'; cohort='temporal_smoke' if temporal else 'smoke'
    model='qwen3_14b' if reasoning else 'qwen3_4b'
    settings=f'''# Sửa duy nhất các biến điều phối này.
MODEL_KEY = "{model}"
EXPERIMENT = "{exp}"
COHORT = "{cohort}"  # smoke / calibration_dev / calibration_validation / test / temporal / temporal_smoke
REASONING = {reasoning}
REVISION = None         # None = dùng revision trong configs/models.json; pin trước chạy thật
SHARD_ID = 0
SHARD_COUNT = 1
OWNER = "viet"          # ASCII, đổi theo tên thành viên
RETRY_FAILED = False    # True thử lại dòng lỗi, không chạy lại dòng đã thành công
RUN_NAME = f"{{OWNER}}_{{MODEL_KEY}}_{{EXPERIMENT}}_{{COHORT}}_{{'reason' if REASONING else 'direct'}}_s{{SHARD_ID}}of{{SHARD_COUNT}}"
'''
    intro=f'# {num} – {title}\nChọn GPU, chạy từng ô. Mặc định smoke. Sử dụng config và prompt chung. Sau khi smoke ổn và đóng băng config, đổi COHORT theo README. '
    if temporal: intro+='Phải review temporal_review.csv, approve rồi đóng gói lại trước khi chạy; không dùng ngày đăng tự động.'
    if reasoning: intro+='Đây là nhánh phân tích bổ sung, không trộn với kết quả chính; chạy cùng Qwen3-14B cả hai chế độ, và R1 (reasoning bắt buộc).'
    preflight='''from vntlqa.data import load_data, select
q,m,t,manifest = load_data(ROOT)
ids = select(m,t,COHORT,EXPERIMENT,SHARD_ID,SHARD_COUNT)
print("Số mẫu:", len(ids), "| ví dụ:", ids[:5])
assert ids, "Không có mẫu phù hợp. Kiểm tra cohort hoặc hoàn thành temporal_review.csv."
'''
    run='''from vntlqa.inference import run
run_path = run(ROOT,RUNS,RUN_NAME,MODEL_KEY,EXPERIMENT,COHORT,
               shard_id=SHARD_ID,shard_count=SHARD_COUNT,reasoning=REASONING,
               revision=REVISION,retry_failed=RETRY_FAILED)
print("Run:",run_path)
'''
    nb(f'{num}_{["","direct","irac","temporal","oracle","reasoning"][int(num)]}.ipynb',[md(intro),code(settings),code(SETUP),code(preflight),code(INSTALL),code(run),code(EXPORT)])
nb('06_llm_judge.ipynb',[md('# 06 – LLM-as-a-judge\nChạy từng trọng tài ở runtime riêng; upload các ZIP predictions. Chạy plain và rule trên cùng tập hiệu chuẩn. Silver không được chấm tính đúng thời điểm; gold phải có rà soát.'),code('''MODEL_KEY = "gpt_oss_20b"  # hoặc aya_32b
MODE = "rule"             # plain / rule
SCOPE = "silver"          # silver / gold
OWNER = "viet"
RUN_TAG = "smoke_batch1"   # đổi khi đổi danh sách prediction ZIP
REVISION = None
RETRY_FAILED = False
RUN_NAME = f"{OWNER}_{MODEL_KEY}_{MODE}_{SCOPE}_{RUN_TAG}"
# Với VSCode: điền đường dẫn ZIP hoặc predictions.jsonl.
PREDICTION_PATHS = []
'''),code(SETUP),code(INSTALL),code('''from vntlqa.runtime import extract_zip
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
assert pred_files, "Upload ZIP của notebook chạy model trước."
print("Prediction files:",len(pred_files))
'''),code('''from vntlqa.judge import run
run_path = run(ROOT,RUNS,RUN_NAME,MODEL_KEY,pred_files,MODE,SCOPE,
               revision=REVISION,retry_failed=RETRY_FAILED)
print(run_path)
'''),code(EXPORT)])
print('Notebooks:',len(list((ROOT/'notebooks').glob('*.ipynb'))))
