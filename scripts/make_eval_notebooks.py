"""Generate the three evaluation notebooks from the current evaluation bundle."""
from pathlib import Path
import json,hashlib,re
from make_notebooks import CHECK_SETUP,AUTH,INSTALL,md,code
ROOT=Path(__file__).resolve().parents[1];NB=ROOT/'notebooks'/'evaluation'
bundle=NB/'vntlqa-eval-v2.zip'
hash_=hashlib.sha256(bundle.read_bytes()).hexdigest()
setup=re.sub(r'COMMIT_SHA = "[0-9a-f]+"','COMMIT_SHA = GITHUB_REF',CHECK_SETUP)
setup=setup.replace('BUNDLE_NAME = "vntlqa-colab-bundle.zip"','BUNDLE_NAME = "vntlqa-eval-v2.zip"')
setup=setup.replace('notebooks/smoke_test/{BUNDLE_NAME}','notebooks/evaluation/{BUNDLE_NAME}')
setup=re.sub(r'BUNDLE_SHA256 = "[0-9a-f]+"',f'BUNDLE_SHA256 = "{hash_}"',setup)
setup += '''if COLAB:
    drive.mount("/content/drive")
    INPUT_RUNS = Path("/content/drive/MyDrive/VNTLQA_runs_v3")
    RUNS = Path("/content/drive/MyDrive/VNTLQA_eval_v2")
else:
    INPUT_RUNS = Path.cwd() / "results/incoming"
    RUNS = Path.cwd() / "results/eval_v2"
RUNS.mkdir(parents=True,exist_ok=True)
sources = PREDICTION_PATHS or [INPUT_RUNS]
print("Prediction sources:",sources,"| output:",RUNS)
'''
common='''GITHUB_REF = "main"  # Sau khi push bundle mới; thay bằng SHA commit GitHub để pin.
COHORT = "smoke"      # smoke | calibration_dev | calibration_validation | calibration_100 | test | full | temporal*
EXPERIMENT = "E1"
SCOPE = "silver"      # silver / gold (gold cần mẫu đã approved)
RUN_TAG = "r01"
PREDICTION_PATHS = []  # [] = tự tìm cả folder và ZIP trên Drive, gồm r01/r02.
CONFIRM_FROZEN = False
REQUIRE_PIN = COHORT not in ("smoke","calibration_dev","temporal_smoke","temporal_calibration_dev")
if REQUIRE_PIN and not CONFIRM_FROZEN:
    raise ValueError("Chốt config trên dev trước khi đánh giá validation/test/full.")
if REQUIRE_PIN:
    import re
    assert re.fullmatch(r"[0-9a-f]{40}",GITHUB_REF), "Pin commit GitHub của evaluation bundle."
'''
py_settings=common+'''BERTSCORE = True
BERT_REVISION = None   # Lấy SHA từ manifest smoke; bắt buộc ở validation/test.
BATCH_SIZE = 8
DEVICE = None         # None tự chọn CUDA / CPU.
'''
py_run='''from pathlib import Path
cmd = [sys.executable, str(ROOT/"scripts/evaluate_predictions.py"),
       "--incoming", *map(str,sources), "--output", str(RUNS/f"python_v2_{EXPERIMENT}_{COHORT}_{SCOPE}_{RUN_TAG}"),
       "--cohort",COHORT,"--experiment",EXPERIMENT,"--scope",SCOPE,"--batch-size",str(BATCH_SIZE)]
if not BERTSCORE: cmd.append("--skip-bertscore")
if BERT_REVISION: cmd += ["--bert-revision", BERT_REVISION]
if DEVICE: cmd += ["--device", DEVICE]
subprocess.check_call(cmd)
'''
def write(name,cells,gpu=True):
    for i,c in enumerate(cells):c['id']=f'cell-{i+1:02d}'
    nb={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'colab':{'provenance':[]},**({'accelerator':'GPU'} if gpu else {})},'nbformat':4,'nbformat_minor':5}
    (NB/name).write_text(json.dumps(nb,ensure_ascii=False,indent=2),encoding='utf-8')
write('00_python_metrics.ipynb',[md('# Python evaluation v2\nĐọc kết quả có sẵn; BERTScore ưu tiên GPU. Không sinh lại câu trả lời.'),code(py_settings),code(setup),
    code('''if BERTSCORE:
    subprocess.check_call([sys.executable,"-m","pip","install","-r",str(ROOT/"requirements-evaluation.txt")])
'''),code(py_run),code('''import pandas as pd
out = RUNS/f"python_v2_{EXPERIMENT}_{COHORT}_{SCOPE}_{RUN_TAG}"
report = pd.read_csv(out/"summary.csv")
display(report[report["split"]=="ALL"])
print("BERTScore:",json.loads((out/"manifest.json").read_text())["bertscore"])
''')])
for name,key in [('90_judge_gptoss','gpt_oss_20b'),('91_judge_aya','aya_32b')]:
    settings=common+f'''MODEL_KEY = "{key}"
MODE = "plain"       # plain (chính) / rule (ablation: thêm tín hiệu Python)
REVISION = None      # SHA của judge, pin ở validation/test/full
RETRY_FAILED = False
RUN_NAME = f"{{MODEL_KEY}}_v2_{{EXPERIMENT}}_{{COHORT}}_{{MODE}}_{{SCOPE}}_{{RUN_TAG}}"
'''
    run='''from vntlqa.judge import run
from vntlqa.runtime import export_run
run_path=run(ROOT,RUNS,RUN_NAME,MODEL_KEY,sources,MODE,SCOPE,
             revision=resolved_revision,retry_failed=RETRY_FAILED,
             cohort=COHORT,experiment=EXPERIMENT)
print(export_run(run_path))
'''
    write(name+'.ipynb',[md(f'# {name} — K/P/C/R (0–4)\nGPU đủ VRAM, đọc prediction ZIP/folder; không chấm P trên silver.'),code(settings),code(setup),code(INSTALL),code(AUTH),code(run)])
print('Evaluation notebooks:',hash_)
