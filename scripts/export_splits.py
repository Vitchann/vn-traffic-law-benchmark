"""Xuất danh sách cố định, không đổi CSV hoặc metadata gốc."""
import csv,sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from vntlqa.data import load_data,sha
q,m,t,man=load_data(ROOT)
out=ROOT/'dataset'/'splits';out.mkdir(exist_ok=True)
groups={
 'smoke_12':sorted(k for k,r in m.items() if r['in_smoke']=='1'),
 'calibration_100':sorted(k for k,r in m.items() if r['split'] in ('calibration_dev','calibration_validation')),
 'full':sorted(m),
 'test_1599':sorted(k for k,r in m.items() if r['split']=='test'),
}
expected={'smoke_12':12,'calibration_100':100,'full':1699,'test_1599':1599}
result={}
for name,ids in groups.items():
 assert len(ids)==expected[name]
 p=out/(name+'.csv')
 with p.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=['Mã','split','Câu hỏi']);w.writeheader()
  w.writerows({'Mã':i,'split':m[i]['split'],'Câu hỏi':q[i]['Câu hỏi']} for i in ids)
 result[name]={'count':len(ids),'sha256':sha(p)}
(out/'manifest.json').write_text(json.dumps(result,indent=2)+'\n')
print(result)
