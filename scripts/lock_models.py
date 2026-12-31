"""Lock exact HF commit before shared runs. Run with HF account access; no token written."""
import json,sys
from pathlib import Path
from huggingface_hub import HfApi
p=Path(__file__).resolve().parents[1]/'configs'/'models.json'
obj=json.loads(p.read_text(encoding='utf-8')); keys=sys.argv[1:] or list(obj); api=HfApi()
for k in keys:
    if k not in obj: raise ValueError(k)
    if obj[k].get('revision'): print(k,'already pinned',obj[k]['revision']); continue
    obj[k]['revision']=api.model_info(obj[k]['id']).sha
    print(k,obj[k]['revision'])
p.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
