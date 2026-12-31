"""Rebuild split and metadata from frozen CSV + original audit. No question/answer edits."""
from pathlib import Path
import csv, hashlib, json, random, datetime, collections, re
ROOT = Path(__file__).resolve().parents[1]
D = ROOT/'dataset'
csv.field_size_limit(100_000_000)
def read(path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))
def write(path, rows, fields=None):
    with open(path,'w', encoding='utf-8-sig', newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0])); w.writeheader(); w.writerows(rows)
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def stratified(rows, n, seed):
    groups=collections.defaultdict(list)
    for row in rows:
        groups[(row['publication_period'],row['source'],row['basis_quality_group'])].append(row)
    keys=sorted(groups)
    quotas={k: n*len(groups[k])//len(rows) for k in keys}
    for k in sorted(keys,key=lambda k: -(n*len(groups[k])%len(rows)))[:n-sum(quotas.values())]:
        quotas[k]+=1
    rng=random.Random(seed)
    result=[]
    for k in keys:
        group=sorted(groups[k],key=lambda r:r['Mã']); rng.shuffle(group); result+=group[:quotas[k]]
    assert len(result)==n
    return {r['Mã'] for r in result}
def main():
    if (D/'temporal_review.csv').exists():
        existing=read(D/'temporal_review.csv')
        if any(r.get('review_status')!='pending' or any(v for k,v in r.items() if k not in ('Mã','cohort','review_status')) for r in existing):
            raise SystemExit('Temporal review already contains work; back up/reconcile manually.')
    source=D/'vntlqa.csv'
    raw=read(source); audit={r['Mã']:r for r in read(D/'basis_audit_v3.csv')}
    assert len(raw)==len({r['Mã'] for r in raw})==1699
    assert sha(source)=='5f554c46528c59cfdfe2209cbb30d1f09bad9204549de97abfc5254b17515d50'
    metadata=[]
    for r in raw:
        a=audit[r['Mã']]; date=datetime.datetime.strptime(r['Ngày đăng'],'%d/%m/%Y').date()
        status=a['Trạng thái']; group='automatic_no_issue' if status=='extracted_no_detected_issue' else 'needs_review'
        metadata.append({'Mã':r['Mã'],'publication_date':str(date),'publication_period':'before_2025' if date.year<2025 else 'from_2025',
            'source':r['Nguồn'],'question_marks':r['Số dấu hỏi'],'question_words':len(r['Câu hỏi'].split()),'answer_words':len(r['Câu trả lời'].split()),
            'basis_chars':len(r['Căn cứ pháp lý']),'basis_review_status':status,'basis_quality_group':group,
            'basis_corpus_count':a['Số căn cứ nguyên văn corpus'],'basis_excerpt_count':a['Số căn cứ có trích đoạn đã đối chiếu'],
            'basis_link_only_count':a['Số căn cứ chỉ có link (đợt v3)'],'basis_audit_notes':a['Ghi chú phát hiện tự động']})
    dev=stratified(metadata,50,42); val=stratified([r for r in metadata if r['Mã'] not in dev],50,43)
    test=[r for r in metadata if r['Mã'] not in dev|val]
    smoke=stratified([r for r in metadata if r['Mã'] in dev],12,44)
    temporal=stratified(test,200,45)
    reserve=stratified([r for r in test if r['Mã'] not in temporal],50,46)
    for r in metadata:
        k=r['Mã']; r['split']='calibration_dev' if k in dev else 'calibration_validation' if k in val else 'test'
        r['in_smoke']=int(k in smoke); r['temporal_candidate']=int(k in temporal); r['temporal_reserve']=int(k in reserve)
    write(D/'vntlqa_metadata.csv',metadata)
    fields=['Mã','cohort','review_status','reference_date','reference_date_basis','event_date','reference_answer','reference_evidence','reference_citations_json','comparison_date','comparison_answer','comparison_evidence','comparison_citations_json','rule_change_status','transition_rule','reviewer1','reviewer2','adjudicator','notes']
    template=[{'Mã':r['Mã'],'cohort':'calibration' if r['Mã'] in dev|val else 'candidate' if r['Mã'] in temporal else 'reserve','review_status':'pending'} for r in metadata if r['Mã'] in dev|val|temporal|reserve]
    write(D/'temporal_review.csv',template,fields)
    manifest={'dataset_sha256':sha(source),'metadata_sha256':sha(D/'vntlqa_metadata.csv'),'audit_sha256':sha(D/'basis_audit_v3.csv'),'seed':42,'n':len(raw),'split_counts':dict(collections.Counter(r['split'] for r in metadata)),'smoke':len(smoke),'temporal_candidates':len(temporal),'reserve':len(reserve),'date_range':[min(r['publication_date'] for r in metadata),max(r['publication_date'] for r in metadata)],'period_counts':dict(collections.Counter(r['publication_period'] for r in metadata)),'source_counts':dict(collections.Counter(r['source'] for r in metadata)),'basis_status_counts':dict(collections.Counter(r['basis_review_status'] for r in metadata))}
    (D/'split_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(manifest,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
