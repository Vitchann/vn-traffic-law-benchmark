"""CPU smoke test with deterministic test doubles. Never writes real results."""
import sys,tempfile,subprocess,json,csv,hashlib,shutil,zipfile
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from vntlqa.data import load_data,select,build_prompt,sha,load_json,validate_temporal
from vntlqa.runtime import archive_run,read_jsonl,export_run
from vntlqa.inference import run as infer
from vntlqa.judge import run as judge
from vntlqa.evaluation import judge_json,signals
from vntlqa.model import ContextOverflow
class Stub:
    def __init__(self,spec,cfg,revision): self.judge=spec['group']=='judge'
    def generate(self,prompt,seed):
        answer=json.dumps(dict(K=4,P=None,C=3,R=2,temporal_status='not_assessed',hallucination='undetermined',reason='TEST DOUBLE')) if self.judge else 'TEST DOUBLE: '+str(seed)
        return dict(answer=answer,input_tokens=10,output_tokens=10,seconds=0.,finish_reason='stopped')
class InterruptingStub(Stub):
    def __init__(self,spec,cfg,revision):
        super().__init__(spec,cfg,revision)
        self.calls=0
    def generate(self,prompt,seed):
        self.calls+=1
        if self.calls>2: raise KeyboardInterrupt('TEST interruption')
        return super().generate(prompt,seed)
class FailingStub(Stub):
    def generate(self,prompt,seed):
        raise ContextOverflow('TEST overflow')

def check_export(path,stem,planned,received):
    expected={stem+'.jsonl',stem+'.csv','manifest.json'}
    checkpoint=path/(stem+'.jsonl')
    before=checkpoint.read_bytes() if checkpoint.exists() else b''
    summary=export_run(path)
    assert summary['planned']==planned and summary['received']==received
    assert summary['missing']==planned-received
    assert summary==load_json(path/'manifest.json')['summary']
    assert {p.name for p in path.iterdir()}==expected
    assert checkpoint.read_bytes()==before
    with (path/(stem+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==planned and sum(r['status']=='missing' for r in rows)==planned-received
    assert dict(Counter(r['status'] for r in rows))==summary['status_counts']
    with zipfile.ZipFile(archive_run(path)) as z:
        assert set(z.namelist())=={path.name+'/'+n for n in expected}
    assert checkpoint.read_bytes()==before

def revision(spec):return 'test-double'
q,m,t,man=load_data(ROOT)
assert len(q)==1699
assert sha(ROOT/'dataset'/'vntlqa.csv')=='5f554c46528c59cfdfe2209cbb30d1f09bad9204549de97abfc5254b17515d50'
dev=set(select(m,t,'calibration_dev','E1'));val=set(select(m,t,'calibration_validation','E1'));test=set(select(m,t,'test','E1'));smoke=set(select(m,t,'smoke','E1'))
assert len(dev)==len(val)==50 and len(test)==1599 and len(smoke)==12 and smoke<=dev
assert not dev&val and not test&(dev|val)
assert not select(m,t,'temporal','E3')
s0=set(select(m,t,'test','E1',0,2));s1=set(select(m,t,'test','E1',1,2))
assert s0|s1==test and not s0&s1
for k in smoke:
    for e in ('E1','E2'):
        prompt=build_prompt(q[k],None,e,load_json(ROOT/'configs'/'prompts.json'))
        assert q[k]['Câu hỏi'] in prompt and q[k]['Câu trả lời'] not in prompt
assert signals('Điều 10 12/2020/NĐ-CP','Điều 10 13/2020/NĐ-CP','')['explicit_document_article']['f1']==0.
try:judge_json('{"K":2}','silver')
except ValueError:pass
else:raise AssertionError('Invalid judge accepted')
with tempfile.TemporaryDirectory() as tmp:
    base=Path(tmp); incoming=base/'incoming'; incoming.mkdir(); out=base/'outputs'
    paths=[]
    for e in ('E1','E2'):
        try:
            infer(ROOT,base,e,'qwen3_4b',e,'smoke',model_factory=InterruptingStub,resolve_revision=revision)
        except KeyboardInterrupt: pass
        else: raise AssertionError('Expected interrupted prediction run')
        check_export(base/e,'predictions',12,2)
        p=infer(ROOT,base,e,'qwen3_4b',e,'smoke',model_factory=Stub,resolve_revision=revision)
        assert len(read_jsonl(p/'predictions.jsonl'))==12
        check_export(p,'predictions',12,12)
        infer(ROOT,base,e,'qwen3_4b',e,'smoke',model_factory=Stub,resolve_revision=revision)
        assert len(read_jsonl(p/'predictions.jsonl'))==12
        paths.append(p/'predictions.jsonl');archive_run(p,incoming/(e+'.zip'))
    for j in ('gpt_oss_20b','aya_32b'):
        try:
            judge(ROOT,base,j,j,paths,model_factory=InterruptingStub,resolve_revision=revision)
        except KeyboardInterrupt: pass
        else: raise AssertionError('Expected interrupted judge run')
        check_export(base/j,'judgments',24,2)
        p=judge(ROOT,base,j,j,paths,model_factory=Stub,resolve_revision=revision)
        assert len(read_jsonl(p/'judgments.jsonl'))==24
        assert all(r['status']=='ok' and r['scores']['K']==4 and r['rubric_version']=='2.0' for r in read_jsonl(p/'judgments.jsonl'))
        check_export(p,'judgments',24,24)
        judge(ROOT,base,j,j,paths,model_factory=Stub,resolve_revision=revision)
        assert len(read_jsonl(p/'judgments.jsonl'))==24
        archive_run(p,incoming/(j+'.zip'))
    subprocess.run([sys.executable,str(ROOT/'scripts'/'merge_results.py'),'--incoming',str(incoming),'--output',str(out)],check=True)
    assert len(read_jsonl(out/'predictions.jsonl'))==24 and len(read_jsonl(out/'judgments.jsonl'))==48
    with (out/'human_scores_template.csv').open(encoding='utf-8-sig',newline='') as f:
        assert all(row['score_max']=='4' for row in csv.DictReader(f))
    with (out/'dual_judge.csv').open(encoding='utf-8-sig',newline='') as f: assert len(list(csv.DictReader(f)))==24
    subprocess.run([sys.executable,str(ROOT/'scripts'/'analyze_pairs.py'),str(out)],check=True)
    with (out/'paired_deltas.csv').open(encoding='utf-8-sig',newline='') as f: assert len(list(csv.DictReader(f)))==8
    failed=infer(ROOT,base,'retry','qwen3_4b','E1','smoke',model_factory=FailingStub,resolve_revision=revision)
    check_export(failed,'predictions',12,12)
    assert load_json(failed/'manifest.json')['summary']['status_counts']=={'context_overflow':12}
    infer(ROOT,base,'retry','qwen3_4b','E1','smoke',model_factory=Stub,resolve_revision=revision)
    assert len(read_jsonl(failed/'predictions.jsonl'))==12
    infer(ROOT,base,'retry','qwen3_4b','E1','smoke',retry_failed=True,model_factory=Stub,resolve_revision=revision)
    assert len(read_jsonl(failed/'predictions.jsonl'))==24
    check_export(failed,'predictions',12,12)
    assert load_json(failed/'manifest.json')['summary']['status_counts']=={'ok':12}
    # Synthetic temporal row solely in temp copy: prove E3/E4 gating and content separation.
    local=base/'repo'; shutil.copytree(ROOT/'dataset',local/'dataset'); shutil.copytree(ROOT/'configs',local/'configs'); shutil.copytree(ROOT/'src',local/'src')
    datepath=local/'dataset'/'temporal_review.csv'
    with datepath.open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f)); fields=list(rows[0])
    item=next(r for r in rows if r['Mã'] in smoke)
    item.update(review_status='approved', reference_date='2020-01-01',reference_date_basis='synthetic only',reference_answer='TEST GOLD ANSWER MUST NEVER ENTER INPUT',reference_evidence='TEST EVIDENCE',reference_citations_json=json.dumps([dict(document='TEST',article='1',clause=None,point=None,valid_from='2019-01-01',valid_to=None,source_url='https://example.com')]),rule_change_status='not_assessed',reviewer1='TEST A',reviewer2='TEST B')
    with datepath.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    _,lm,lt,_=load_data(local); assert select(lm,lt,'temporal_smoke','E3')==[item['Mã']]
    for e in ('E3','E4'):
        text=build_prompt(q[item['Mã']],item,e,load_json(ROOT/'configs'/'prompts.json'))
        assert item['reference_answer'] not in text; assert ('TEST EVIDENCE' in text)==(e=='E4')
print('PASS: immutable dataset, partition, prompt isolation, temporal gate, mock inference/resume/judges/archive/merge. No GPU tests.')

# V3: fixed exported cohorts, all 13 dedicated notebooks and no leakage.
from vntlqa.model import completion_prompt
import ast
import re
registry=load_json(ROOT/'configs'/'models.json')
primary={k:v for k,v in registry.items() if v.get('panel')=='inference_13'}
assert len(primary)==13 and len({v['hf_secret'] for v in primary.values()})==13
assert set(select(m,t,'calibration_100','E1'))==dev|val
assert set(select(m,t,'full','E2'))==dev|val|test
assert len(select(m,t,'full','E1'))==1699
for mode in ('smoke','calibration_100','test','full'):
    parts=[set(select(m,t,mode,'E1',j,3)) for j in range(3)]
    assert set.union(*parts)==set(select(m,t,mode,'E1'))
    assert sum(map(len,parts))==len(set.union(*parts))
smoke_notebooks=ROOT/'notebooks'/'smoke_test'
for file in (ROOT/'notebooks').rglob('*.ipynb'):
    nb=load_json(file)
    for cell in nb['cells']:
        if cell['cell_type']=='code': ast.parse(''.join(cell['source']))
assert len(list(smoke_notebooks.glob('*.ipynb')))==14
keys=set()
pins=set()
for file in smoke_notebooks.glob('*.ipynb'):
    cells=[''.join(c['source']) for c in load_json(file)['cells'] if c['cell_type']=='code']
    assert not any('OWNER' in c for c in cells)
    setup = next(c for c in cells if 'COMMIT_SHA = ' in c)
    assert 'vntlqa-colab-bundle.zip' in setup
    pin=re.search(r'COMMIT_SHA = "([0-9a-f]{40})"',setup)
    bundle_hash=re.search(r'BUNDLE_SHA256 = "([0-9a-f]{64})"',setup)
    assert pin and bundle_hash
    pins.add(pin.group(1))
    assert bundle_hash.group(1)==sha(smoke_notebooks/'vntlqa-colab-bundle.zip')
    assert 'GH_TOKEN' in setup and 'files.upload' not in ''.join(cells)
    assert 'files.download' not in ''.join(cells)
    settings=next((c for c in cells if 'MODEL_KEY = ' in c),None)
    if settings is None: continue
    ns={}; exec(settings,ns); key=ns['MODEL_KEY']; keys.add(key)
    if key in primary:
        suffix='_reason' if ns['REASONING'] else ''
        assert ns['RUN_NAME']==f'{key}_E1_smoke12{suffix}_r01'
        exec(settings.replace('SHARD_COUNT = 1','SHARD_COUNT = 2').replace('SHARD_ID = 0','SHARD_ID = 1'),ns)
        assert ns['RUN_NAME']==f'{key}_E1_smoke12{suffix}_s1of2_r01'
        if registry[key]['adapter']=='qwen3':
            exec(settings.replace('REASONING = False','REASONING = True'),ns)
            assert ns['RUN_NAME']==f'{key}_E1_smoke12_reason_r01'
    else:
        assert ns['RUN_NAME']==f'{key}_rule_silver_r01'
        assert ns['RUN_MODE']=='smoke_12' and ns['EXPERIMENT']=='E1'
assert len(pins)==1
assert keys==set(primary)
eval_dir=ROOT/'notebooks'/'evaluation'
assert len(list(eval_dir.glob('*.ipynb')))==3
for file in eval_dir.glob('*.ipynb'):
    cells=[''.join(c['source']) for c in load_json(file)['cells'] if c['cell_type']=='code']
    assert sha(eval_dir/'vntlqa-eval.zip') in ''.join(cells)
    assert 'notebooks/evaluation/' in ''.join(cells)
for kind in ('pho','lawvina','qa_completion','base_completion','gguf_vistral'):
    assert 'SAMPLE QUESTION' in completion_prompt(kind,'SAMPLE QUESTION')
with tempfile.TemporaryDirectory() as tmp:
    base=Path(tmp)
    for key,spec in primary.items():
        p=infer(ROOT,base,key,key,'E1','smoke',reasoning=spec['adapter']=='r1',
                model_factory=Stub,resolve_revision=revision)
        assert len(read_jsonl(p/'predictions.jsonl'))==12
        summary=export_run(p)
        assert summary['planned']==12 and summary['status_counts']['ok']==12
        assert {f.name for f in p.iterdir()}=={'predictions.jsonl','predictions.csv','manifest.json'}
        cfg=load_json(p/'manifest.json')['config']
        assert cfg['quantization']==spec.get('quantization','nf4')
        if spec['adapter']=='r1': assert cfg['max_new_tokens']==4096
        elif 'max_new_tokens' in spec: assert cfg['max_new_tokens']==spec['max_new_tokens']
print('PASS: 13 generator smoke TEST DOUBLE, fixed cohorts, shards, notebook compile, CSV export. No GPU execution.')
