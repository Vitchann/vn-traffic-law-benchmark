import json, os, sys, platform, zipfile, importlib.metadata, hashlib, re
from pathlib import Path
from .data import digest,load_json,sha
def versions():
    v={'python':platform.python_version()}
    for k in ('torch','transformers','accelerate','bitsandbytes','huggingface_hub','kernels','openai-harmony','llama-cpp-python','einops','tiktoken'):
        try: v[k]=importlib.metadata.version(k)
        except importlib.metadata.PackageNotFoundError: pass
    try:
        import torch
        v['gpu']=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        v['cuda']=torch.version.cuda
        v['bf16']=bool(torch.cuda.is_bf16_supported()) if torch.cuda.is_available() else False
    except ImportError: pass
    return v
def load_config(root,name): return load_json(Path(root)/'configs'/f'{name}.json')
def read_jsonl(path):
    if not Path(path).exists(): return []
    with open(path,encoding='utf-8') as f:
        return [json.loads(x) for x in f if x.strip()]
def line_write(path,row):
    with open(path,'a',encoding='utf-8') as f:
        f.write(json.dumps(row,ensure_ascii=False)+'\n'); f.flush(); os.fsync(f.fileno())
def seed_for(seed,key): return (seed+int(hashlib.sha256(key.encode()).hexdigest()[:8],16))%2**32
def safe_name(s):
    if not re.fullmatch(r'[A-Za-z0-9_.-]+',s) or s in ('.','..'): raise ValueError('Use ASCII run name')
    return s
def open_run(base,name,manifest):
    path=Path(base)/safe_name(name); path.mkdir(parents=True,exist_ok=True)
    p=path/'manifest.json'
    if p.exists():
        previous=load_json(p); expected={k:v for k,v in previous.items() if k!='environment'}
        if expected!={k:v for k,v in manifest.items() if k!='environment'}: raise ValueError('Run config/inputs changed; use new run name')
        if previous.get('environment')!=manifest.get('environment'): raise ValueError('Runtime version/GPU differs; use a new run and keep results separate')
    else: p.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    return path
def archive_run(path,dest=None):
    path=Path(path); dest=Path(dest) if dest else path.parent/f'{path.name}.zip'
    with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(path.glob('*')):
            if p.is_file(): z.write(p,arcname=f'{path.name}/{p.name}')
    return dest
def extract_zip(path,target):
    target=Path(target).resolve(); target.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(path) as z:
        for n in z.namelist():
            p=(target/n).resolve()
            if not p.is_relative_to(target): raise ValueError('Unsafe archive path')
        z.extractall(target)
    return target

def export_run(path):
    """Export latest row per planned ID (including missing/errors) without mutating JSONL."""
    import csv, collections
    path=Path(path); manifest=load_json(path/'manifest.json')
    pred=manifest['kind']=='prediction'; src='predictions' if pred else 'judgments'
    key='prediction_id' if pred else 'judge_record_id'
    rows=list({r[key]:r for r in read_jsonl(path/(src+'.jsonl'))}.values())
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (path/(src+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for row in rows:
            w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in row.items()})
    if pred:
        planned=manifest['planned_ids']; by_id={r['id']:r for r in rows}
    else:
        planned=list(manifest['predictions']); by_id={r['prediction_id']:r for r in rows}
    with (path/'coverage.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['id' if pred else 'prediction_id','status','finish_reason','error']); w.writeheader()
        for i in planned:
            r=by_id.get(i,{});w.writerow({('id' if pred else 'prediction_id'):i,'status':r.get('status','missing'),'finish_reason':r.get('finish_reason',''),'error':r.get('error','')})
    report=dict(planned=len(planned),received=len(by_id),missing=len(set(planned)-set(by_id)),
                status_counts=dict(collections.Counter(r['status'] for r in rows)),
                length_cap=sum(r.get('finish_reason')=='length' for r in rows))
    (path/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    return report
