"""Metric fixtures, rubric boundaries and end-to-end metric export (no network/GPU)."""
import csv,json,sys,tempfile,subprocess,zipfile,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from vntlqa.automatic_metrics import automatic,bleu_counts,bleu_from_counts,monetary_keys
from vntlqa.evaluation import judge_json
from vntlqa.data import load_data,select,digest
from vntlqa.runtime import line_write
from evaluate_predictions import evaluate
from merge_results import weighted_kappa

x=automatic('Điều 10 12/2020/NĐ-CP phạt 100.000 đồng',
            'Điều 10 12/2020/NĐ-CP phạt 100.000 đồng','')
for k in ('rouge_l','legal_citation_precision','legal_citation_recall','legal_citation_f1','monetary_f1','answer_coverage'):
    assert x[k]==1, (k,x)
assert abs(x['bleu']-100)<1e-9
assert automatic('Điều 11 12/2020/NĐ-CP phạt 200.000 đồng','Điều 10 12/2020/NĐ-CP phạt 100.000 đồng','')['monetary_f1']==0
assert automatic('Điều 11 12/2020/NĐ-CP','Điều 10 12/2020/NĐ-CP','')['legal_citation_f1']==0
assert monetary_keys('từ 2 đến 3 triệu đồng')=={2000000,3000000}
assert monetary_keys('từ 400.000 đến 600.000 đồng')=={400000,600000}
assert monetary_keys('1,5 triệu đồng')=={1500000}
assert monetary_keys('2 đồng đến 3 triệu đồng')=={2,3000000}
assert automatic('abc','def','')['legal_citation_f1'] is None
assert automatic('a a a','a b','')['answer_coverage']==0.5
assert bleu_from_counts(bleu_counts('a b','a b'))==100
assert bleu_from_counts(bleu_counts('a','b'))==0
assert 0<bleu_from_counts(bleu_counts('a b c d','a b c e'))<100
r=dict(K=4,P=None,C=3,R=0,temporal_status='not_assessed',hallucination='undetermined',reason='test')
assert judge_json(json.dumps(r),'silver')['K']==4
for altered,version in [(dict(r,K=5),'2.0'),(dict(r,K=True),'2.0'),(dict(r,P=0),'2.0'),(r,'1.0')]:
    try: judge_json(json.dumps(altered),'silver',version)
    except ValueError: pass
    else: raise AssertionError('Invalid rubric accepted')
assert judge_json(json.dumps(dict(r,K=2,C=1)),'silver','1.0')['K']==2
assert weighted_kappa([0,1,4],[0,1,4],4)==1
assert weighted_kappa([],[],4) is None

class FakeBert:
    def __init__(self,*a,**kw): self.info={'revision':'TEST DOUBLE'}
    def score(self,pairs): return [{'bertscore_status':'ok','bertscore_precision':.5,'bertscore_recall':.5,'bertscore_f1':.5} for _ in pairs]

q,m,t,data=load_data(ROOT);ids=select(m,t,'smoke','E1')
with tempfile.TemporaryDirectory() as temp:
    base=Path(temp); incoming=base/'incoming';rundir=incoming/'pilot';rundir.mkdir(parents=True)
    mf=dict(kind='prediction',signature='fixture',model_key='fake',cohort='smoke',experiment='E1',
            planned_ids=ids,shard_id=0,shard_count=1,dataset_sha256=data['dataset_sha256'],metadata_sha256=data['metadata_sha256'])
    (rundir/'manifest.json').write_text(json.dumps(mf))
    line_write(rundir/'predictions.jsonl',dict(signature='fixture',prediction_id='fixture1',id=ids[0],model_key='fake',experiment='E1',status='ok',answer=q[ids[0]]['Câu trả lời']))
    line_write(rundir/'predictions.jsonl',dict(signature='fixture',prediction_id='fixture2',id=ids[1],model_key='fake',experiment='E1',status='error'))
    with zipfile.ZipFile(incoming/'pilot.zip','w') as z:
        for f in rundir.iterdir():z.write(f,arcname='copy/'+f.name)
    sums=evaluate(ROOT,[incoming],base/'auto',bert_factory=FakeBert)
    overall=next(x for x in sums if x['split']=='ALL')
    assert overall['expected']==12 and overall['received']==2 and overall['success']==1 and overall['missing']==10
    assert overall['coverage']==1/12 and overall['bertscore_f1_n']==1
    assert overall['rouge_l_mean']==1 and overall['corpus_bleu']==100
    assert {p.name for p in (base/'auto').iterdir()}=={'metrics.csv','summary.csv','manifest.json'}
    sums=evaluate(ROOT,[incoming],base/'no_bert',bertscore=False)
    assert next(x for x in sums if x['split']=='ALL')['bertscore_f1_n']==0
    try:evaluate(ROOT,[incoming],base/'auto',bertscore=False)
    except ValueError:pass
    else:raise AssertionError('Overwrote evaluation')
print('PASS: independent Python metrics, missing/duplicate ZIP handling, BERTScore test double, rubric 0–4, legacy validation.')
