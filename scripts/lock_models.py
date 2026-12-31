"""Pin checkpoint trước khi chạy chính. Token chỉ lấy từ environment (không viết vào file)."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from vntlqa.model import revision_of
p=ROOT/'configs'/'models.json'; obj=json.loads(p.read_text(encoding='utf-8'))
keys=sys.argv[1:] or [k for k,v in obj.items() if v.get('panel') in ('inference_13','judge')]
failed=[]
for k in keys:
    if k not in obj: raise ValueError(k)
    try:
        obj[k]['revision']=revision_of(obj[k])
        print(k,obj[k]['revision'])
    except Exception as e:
        # Không in HTTP exception vì có thể chứa URL/header.
        failed.append(k); print(k,'FAILED',type(e).__name__,'- kiểm tra quyền truy cập/checkpoint')
p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
if failed: raise SystemExit('Chưa pin được: '+', '.join(failed))
