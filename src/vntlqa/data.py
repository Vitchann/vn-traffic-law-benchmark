import csv, json, hashlib, datetime
from pathlib import Path

csv.field_size_limit(100_000_000)
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def digest(obj): return hashlib.sha256(json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def load_json(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def read_csv(path):
    with open(path,encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def unique(rows, key):
    out={}
    for r in rows:
        if r[key] in out: raise ValueError(f'Duplicate {key}: {r[key]}')
        out[r[key]]=r
    return out
def iso(s): return datetime.date.fromisoformat(s)
def citations(s,date):
    refs=json.loads(s)
    if not isinstance(refs,list) or not refs: raise ValueError('Need nonempty citations list')
    for ref in refs:
        for k in ['document','article','clause','point','valid_from','valid_to','source_url']:
            if k not in ref: raise ValueError(f'Citation missing {k}')
        if not ref['document'] or not ref['article'] or not str(ref['source_url']).startswith('https://'):
            raise ValueError('Missing cite identifier or URL')
        if iso(ref['valid_from'])>iso(date) or (ref['valid_to'] and iso(ref['valid_to'])<iso(date)):
            raise ValueError('Citation dates conflict with reference date; resolve transition manually')
    return refs
def validate_temporal(r):
    if r['review_status']!='approved': return False
    for k in ('reference_date','reference_date_basis','reference_answer','reference_evidence','reference_citations_json','reviewer1','reviewer2','rule_change_status'):
        if not r[k].strip(): raise ValueError(f"{r['Mã']}: approved but missing {k}")
    if r['reviewer1'].strip()==r['reviewer2'].strip(): raise ValueError('Two distinct reviewers required')
    iso(r['reference_date'])
    if r['event_date']: iso(r['event_date'])
    if r['rule_change_status'] not in ('changed','unchanged','not_assessed'): raise ValueError('Invalid rule_change_status')
    citations(r['reference_citations_json'],r['reference_date'])
    if r['rule_change_status'] in ('changed','unchanged') or any(r[k] for k in ('comparison_date','comparison_answer','comparison_evidence','comparison_citations_json')):
        for k in ('comparison_date','comparison_answer','comparison_evidence','comparison_citations_json'):
            if not r[k].strip(): raise ValueError(f"Comparison incomplete: {r['Mã']} {k}")
        if iso(r['comparison_date'])==iso(r['reference_date']): raise ValueError('Comparison date must differ')
        citations(r['comparison_citations_json'],r['comparison_date'])
    return True
def load_data(root):
    d=Path(root)/'dataset'; m=load_json(d/'split_manifest.json')
    if sha(d/'vntlqa.csv')!=m['dataset_sha256'] or sha(d/'vntlqa_metadata.csv')!=m['metadata_sha256']:
        raise ValueError('Dataset/metadata hash mismatch; restore frozen files')
    questions=unique(read_csv(d/'vntlqa.csv'),'Mã'); meta=unique(read_csv(d/'vntlqa_metadata.csv'),'Mã')
    temporal=unique(read_csv(d/'temporal_review.csv'),'Mã')
    if set(questions)!=set(meta) or not set(temporal)<=set(questions): raise ValueError('ID mismatch')
    for k,r in temporal.items():
        if r['review_status']=='approved': validate_temporal(r)
    split_dir=d/'splits'
    if split_dir.exists():
        exported=load_json(split_dir/'manifest.json')
        expected={'smoke_12':{k for k,r in meta.items() if r['in_smoke']=='1'},
                  'calibration_100':{k for k,r in meta.items() if r['split'] in ('calibration_dev','calibration_validation')},
                  'full':set(meta),'test_1599':{k for k,r in meta.items() if r['split']=='test'}}
        for name,ids in expected.items():
            path=split_dir/(name+'.csv')
            if sha(path)!=exported[name]['sha256']: raise ValueError(f'Split file changed: {name}')
            rows=unique(read_csv(path),'Mã')
            if set(rows)!=ids or len(rows)!=exported[name]['count']: raise ValueError(f'Split ID mismatch: {name}')
            for k,r in rows.items():
                if r['split']!=meta[k]['split'] or r['Câu hỏi']!=questions[k]['Câu hỏi']: raise ValueError(f'Split text mismatch: {k}')
    return questions,meta,temporal,m
def select(meta,temporal,cohort,experiment,shard_id=0,shard_count=1):
    if not 0<=shard_id<shard_count: raise ValueError('Bad shard')
    if cohort not in ('smoke','calibration_dev','calibration_validation','calibration_100','full','test','temporal','temporal_smoke','temporal_calibration_dev','temporal_calibration_validation'): raise ValueError('Bad cohort')
    if experiment in ('E3','E4') and not cohort.startswith('temporal'): raise ValueError('E3/E4 require validated temporal cohort')
    def approved(k): return k in temporal and temporal[k]['review_status']=='approved'
    def matches(k,r):
        if cohort=='full': return True
        if cohort=='calibration_100': return r['split'] in ('calibration_dev','calibration_validation')
        if cohort=='smoke': return r['in_smoke']=='1'
        if cohort=='temporal_smoke': return r['in_smoke']=='1' and approved(k)
        if cohort in ('temporal_calibration_dev','temporal_calibration_validation'): return r['split']==cohort.removeprefix('temporal_') and approved(k)
        if cohort=='temporal': return r['split']=='test' and (r['temporal_candidate']=='1' or r['temporal_reserve']=='1') and approved(k)
        return r['split']==cohort
    return sorted(k for k,r in meta.items() if matches(k,r) and int(hashlib.sha256(k.encode()).hexdigest(),16)%shard_count==shard_id)
def build_prompt(q,t,exp,p):
    blocks=[p['base']]
    if exp=='E2': blocks.append(p['irac'])
    if exp in ('E3','E4'):
        validate_temporal(t); blocks.append(p['temporal'].format(date=t['reference_date']))
        if t['event_date']: blocks.append('Ngày sự việc đã xác minh: '+t['event_date'])
    if exp=='E4': blocks.extend([p['oracle'],t['reference_evidence'],json.dumps(json.loads(t['reference_citations_json']),ensure_ascii=False)])
    blocks.append('Câu hỏi (nguyên văn):\n'+q['Câu hỏi'])
    return '\n\n'.join(blocks)
