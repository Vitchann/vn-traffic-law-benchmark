"""Merge run ZIPs; reject incompatible or contradictory duplicate rows."""
import argparse, csv, collections, json, shutil, statistics, sys, tempfile, hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
from vntlqa.data import digest,load_json,load_data
from vntlqa.runtime import extract_zip,read_jsonl
from vntlqa.evaluation import judge_json,score_max_for
AXES=('K','P','C','R')
def write_csv(p, rows, fields):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader(); w.writerows(rows)
def mean(values): return statistics.mean(values) if values else None
def kappa(a,b):
    if not a: return None
    n=len(a); agree=sum(x==y for x,y in zip(a,b))/n
    ca=collections.Counter(a); cb=collections.Counter(b)
    exp=sum(ca[k]*cb[k] for k in ca)/n**2
    return (agree-exp)/(1-exp) if exp<1 else None
def rubric(m):
    v=m.get('rubric_version',m.get('config',{}).get('rubric_version','1.0'))
    maximum=score_max_for(v)
    if m.get('score_max',maximum)!=maximum: raise ValueError('Rubric scale mismatch')
    return v,maximum

def weighted_kappa(a,b,maximum):
    if not a: return None
    n=len(a); ca=collections.Counter(a); cb=collections.Counter(b)
    obs=sum(((x-y)/maximum)**2 for x,y in zip(a,b))/n
    exp=sum(ca[x]*cb[y]*((x-y)/maximum)**2 for x in ca for y in cb)/n**2
    return 1-obs/exp if exp else None

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--incoming',type=Path,default=ROOT/'results'/'incoming'); parser.add_argument('--output',type=Path,default=ROOT/'results'/'merged'); parser.add_argument('--human',type=Path); args=parser.parse_args()
    output=args.output; output.mkdir(parents=True,exist_ok=True)
    _,meta,_,data=load_data(ROOT)
    pred={}; judge={}; plans={}; manifests={}; judge_plans=set()
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        for n,z in enumerate(sorted(args.incoming.rglob('*.zip'))): extract_zip(z,tmp/str(n))
        files=list(tmp.rglob('manifest.json'))+list(args.incoming.rglob('manifest.json'))
        if not files: raise SystemExit('No run ZIPs/manifests in results/incoming')
        for f in files:
            m=load_json(f)
            if m.get('kind') not in ('prediction','judge'): continue
            if m['dataset_sha256']!=data['dataset_sha256'] or m['metadata_sha256']!=data['metadata_sha256']: raise ValueError(f'Dataset mismatch {f}')
            sig=m['signature']; manifests.setdefault(sig,m)
            is_pred=m['kind']=='prediction'; fn='predictions.jsonl' if is_pred else 'judgments.jsonl'
            if is_pred:
                if sig not in plans: plans[sig]=set()
                plans[sig].update(m['planned_ids'])
            else:
                judge_plans.update((sig,k,h) for k,h in m['predictions'].items())
            key='prediction_id' if is_pred else 'judge_record_id'; store=pred if is_pred else judge
            last={r[key]:r for r in read_jsonl(f.parent/fn)}
            for k,r in last.items():
                if r['signature']!=sig: raise ValueError('Signature mismatch')
                if is_pred and r['id'] not in m['planned_ids']: raise ValueError('Unplanned sample')
                if not is_pred:
                    if m['predictions'].get(r['prediction_id'])!=r['prediction_hash']: raise ValueError('Judge input hash mismatch')
                    version,maximum=rubric(m)
                    if r.get('rubric_version',version)!=version or r.get('score_max',maximum)!=maximum: raise ValueError('Judge row rubric mismatch')
                    if r['status']=='ok': judge_json(json.dumps(r['scores']),m['scope'],version)
                if k in store and digest(store[k])!=digest(r):
                    raise ValueError(f'Conflicting duplicate {k}; resolve before merging')
                store[k]=r
    for r in judge.values():
        if r['prediction_id'] not in pred or r['prediction_hash']!=digest(pred[r['prediction_id']]): raise ValueError('Missing or changed prediction: include its original run ZIP')
    for name,rows in [('predictions',pred),('judgments',judge)]:
        with (output/f'{name}.jsonl').open('w',encoding='utf-8') as f:
            for k,r in sorted(rows.items()): f.write(json.dumps(r,ensure_ascii=False)+'\n')
    coverage=[]; bysig=collections.defaultdict(list)
    for r in pred.values(): bysig[r['signature']].append(r)
    for sig,ids in plans.items():
        results=bysig[sig]; seen={r['id'] for r in results}
        coverage.append(dict(signature=sig,model=manifests[sig]['model_key'],experiment=manifests[sig]['experiment'],cohort=manifests[sig]['cohort'],planned=len(ids),received=len(seen),success=sum(r['status']=='ok' for r in results),length_cap=sum(r.get('finish_reason')=='length' for r in results),missing=len(ids-seen),mean_seconds=mean([r['seconds'] for r in results if r['status']=='ok'])))
    write_csv(output/'coverage.csv',coverage,['signature','model','experiment','cohort','planned','received','success','length_cap','missing','mean_seconds'])
    write_csv(output/'judge_coverage.csv',[{'signature':s,'planned':len([x for x in judge_plans if x[0]==s]),'received':sum(r['signature']==s for r in judge.values()),'success':sum(r['signature']==s and r['status']=='ok' for r in judge.values())} for s in sorted({x[0] for x in judge_plans})],['signature','planned','received','success'])
    groups=collections.defaultdict(list)
    for r in judge.values():
        p=pred[r['prediction_id']]; key=(p['signature'],r['signature'],meta[r['id']]['split'])
        if r['status']=='ok': groups[key].append(r)
    scores=[]
    for (ps,js,split),rs in groups.items():
        row=dict(pred_signature=ps,judge_signature=js,model=manifests[ps]['model_key'],experiment=manifests[ps]['experiment'],judge=manifests[js]['judge_key'],scope=manifests[js]['scope'],mode=manifests[js]['mode'],split=split,cohort=manifests[ps].get('cohort','legacy'),rubric_version=rubric(manifests[js])[0],score_max=rubric(manifests[js])[1],n=len(rs))
        for a in AXES:
            v=[r['scores'][a] for r in rs if r['scores'][a] is not None]; row[a+'_mean']=mean(v); row[a+'_n']=len(v)
        for s in ('aligned_reference','valid_alternative','wrong_version','unsupported','underdetermined','not_assessed'): row['time_'+s]=sum(r['scores']['temporal_status']==s for r in rs)
        scores.append(row)
    scorefields=['pred_signature','judge_signature','model','experiment','judge','scope','mode','split','cohort','rubric_version','score_max','n']+[x for a in AXES for x in (a+'_mean',a+'_n')]+['time_'+s for s in ('aligned_reference','valid_alternative','wrong_version','unsupported','underdetermined','not_assessed')]
    write_csv(output/'judge_scores.csv',scores,scorefields)
    subgroup=collections.defaultdict(list)
    for r in judge.values():
        if r['status']!='ok': continue
        p=pred[r['prediction_id']]
        for dim in ('source','publication_period','basis_quality_group'):
            subgroup[(p['signature'],r['signature'],meta[r['id']]['split'],dim,meta[r['id']][dim])].append(r)
    subrows=[]
    for (ps,js,split,dim,group),rs in subgroup.items():
        row={'pred_signature':ps,'judge_signature':js,'split':split,'dimension':dim,'group':group,'rubric_version':rubric(manifests[js])[0],'score_max':rubric(manifests[js])[1],'n':len(rs)}
        for a in AXES:
            vals=[r['scores'][a] for r in rs if r['scores'][a] is not None]
            row[a+'_mean']=mean(vals);row[a+'_n']=len(vals)
        subrows.append(row)
    write_csv(output/'judge_subgroups.csv',subrows,['pred_signature','judge_signature','split','dimension','group','rubric_version','score_max','n']+[x for a in AXES for x in (a+'_mean',a+'_n')])
    byp=collections.defaultdict(dict)
    for r in judge.values():
        if r['status']=='ok': byp[(r['prediction_id'],r['scope'],r['mode'],rubric(manifests[r['signature']])[0],manifests[r['signature']]['prompt_sha256'],manifests[r['signature']]['config'].get('rules_version'))][r['signature']]=r
    dual=[]
    for (pid,scope,mode,version,prompt_hash,rules_version),rs in byp.items():
        left=[r for r in rs.values() if r['judge_key']=='gpt_oss_20b']; right=[r for r in rs.values() if r['judge_key']=='aya_32b']
        if len(left)!=1 or len(right)!=1: continue
        a,b=left[0],right[0]; row={'prediction_id':pid,'id':a['id'],'scope':scope,'mode':mode,'rubric_version':version,'score_max':score_max_for(version),'judge_a_signature':a['signature'],'judge_b_signature':b['signature']}
        for axis in AXES:
            x,y=a['scores'][axis],b['scores'][axis]; row[axis+'_a']=x; row[axis+'_b']=y; row[axis+'_consensus']=x if x==y and x is not None else None
        for field in ('temporal_status','hallucination'):
            row[field+'_consensus']=a['scores'][field] if a['scores'][field]==b['scores'][field] else None
        row['needs_review']=any(a['scores'][k]!=b['scores'][k] for k in (*AXES,'temporal_status','hallucination')) or any(row[k+'_consensus'] is None for k in ('K','C','R')) or (scope=='gold' and row['P_consensus'] is None)
        dual.append(row)
    dualfields=['prediction_id','id','scope','mode','rubric_version','score_max','judge_a_signature','judge_b_signature']+[x for a in AXES for x in (a+'_a',a+'_b',a+'_consensus')]+['temporal_status_consensus','hallucination_consensus','needs_review']
    write_csv(output/'dual_judge.csv',dual,dualfields)
    agreement=[]; ag=collections.defaultdict(list)
    for r in dual: ag[(r['judge_a_signature'],r['judge_b_signature'],meta[r['id']]['split'])].append(r)
    for (a,b,split),rs in ag.items():
        for axis in AXES:
            pairs=[(r[axis+'_a'],r[axis+'_b']) for r in rs if r[axis+'_a'] is not None and r[axis+'_b'] is not None]
            agreement.append({'judge_a_signature':a,'judge_b_signature':b,'split':split,'axis':axis,'n':len(pairs),'exact_agreement':mean([int(x==y) for x,y in pairs]),'cohen_kappa':kappa([x for x,y in pairs],[y for x,y in pairs]),'weighted_kappa':weighted_kappa([x for x,y in pairs],[y for x,y in pairs],rs[0]['score_max']),'rubric_version':rs[0]['rubric_version'],'score_max':rs[0]['score_max'],'normalized_mae':mean([abs(x-y)/rs[0]['score_max'] for x,y in pairs])})
    write_csv(output/'judge_agreement.csv',agreement,['judge_a_signature','judge_b_signature','split','axis','rubric_version','score_max','n','exact_agreement','cohen_kappa','weighted_kappa','normalized_mae'])
    # Blind template: no candidate model, experiment or judge response exposed.
    questions,_,temporal,_=load_data(ROOT)
    human=[]
    for pid,r in sorted(pred.items(),key=lambda kv:hashlib.sha256(kv[0].encode()).hexdigest()):
        if r['status']!='ok' or meta[r['id']]['split']=='test': continue
        q=questions[r['id']]
        for scope in ('silver','gold'):
            if scope=='silver' and r['experiment'] in ('E3','E4'): continue
            tr=temporal.get(r['id'],{})
            if scope=='gold' and tr.get('review_status')!='approved': continue
            human.append({'prediction_id':pid,'scope':scope,'rubric_version':'2.0','score_max':4,'question':q['Câu hỏi'],'candidate_answer':r['answer'],'reference':tr['reference_answer'] if scope=='gold' else q['Câu trả lời'],'evidence':tr['reference_evidence'] if scope=='gold' else q['Căn cứ pháp lý'],'reference_date':tr['reference_date'] if scope=='gold' else '', 'comparison_evidence':tr.get('comparison_evidence','') if scope=='gold' else '', 'comparison_date':tr.get('comparison_date','') if scope=='gold' else '', 'comparison_answer':tr.get('comparison_answer','') if scope=='gold' else '', 'reference_citations_json':tr.get('reference_citations_json','') if scope=='gold' else '', 'comparison_citations_json':tr.get('comparison_citations_json','') if scope=='gold' else '', 'event_date':tr.get('event_date','') if scope=='gold' else '', 'transition_rule':tr.get('transition_rule','') if scope=='gold' else ''})
    hp=output/'human_scores_template.csv'
    # Preserve a legacy template using the same filename and the 0–2 rubric.
    if hp.exists():
        with hp.open(encoding='utf-8-sig',newline='') as f:
            fields=csv.DictReader(f).fieldnames or []
        if 'rubric_version' not in fields or 'score_max' not in fields:
            hp=output/'human_scores_template_kpcr.csv'
    if not hp.exists(): write_csv(hp,human,['prediction_id','scope','rubric_version','score_max','question','candidate_answer','reference','evidence','reference_date','comparison_date','comparison_answer','comparison_evidence','reference_citations_json','comparison_citations_json','event_date','transition_rule','reviewer1','reviewer2','adjudicator','status',*AXES,'notes'])
    if args.human:
        with args.human.open(encoding='utf-8-sig',newline='') as f:
            human_map={}
            for r in csv.DictReader(f):
                if not (r['status']=='adjudicated' and r['reviewer1'] and r['reviewer2'] and r['reviewer1']!=r['reviewer2']): continue
                v=r.get('rubric_version') or '1.0'; maximum=score_max_for(v)
                if r.get('score_max') and int(r['score_max'])!=maximum: raise ValueError('Human rubric scale mismatch')
                key=(r['prediction_id'],r['scope'],v)
                if key in human_map: raise ValueError('Duplicate adjudicated human row')
                for axis in AXES:
                    if r[axis] not in ('','null',*(str(x) for x in range(maximum+1))): raise ValueError('Invalid human score')
                if r['scope']=='silver' and r['P'] not in ('','null'): raise ValueError('Silver P must be null')
                human_map[key]=r
        comparisons=collections.defaultdict(list)
        for r in judge.values():
            v,maximum=rubric(manifests[r['signature']]); h=human_map.get((r['prediction_id'],r['scope'],v))
            if not h or r['status']!='ok': continue
            for axis in AXES:
                if h[axis] in tuple(str(x) for x in range(maximum+1)) and r['scores'][axis] is not None: comparisons[(r['signature'],meta[r['id']]['split'],axis,v,maximum)].append((int(h[axis]),r['scores'][axis]))
        for r in dual:
            v,maximum=r['rubric_version'],r['score_max']; h=human_map.get((r['prediction_id'],r['scope'],v))
            if not h: continue
            for axis in AXES:
                val=r[axis+'_consensus']
                if h[axis] in tuple(str(x) for x in range(maximum+1)) and val is not None:
                    sig='dual:'+r['judge_a_signature']+'+'+r['judge_b_signature']
                    comparisons[(sig,meta[r['id']]['split'],axis,v,maximum)].append((int(h[axis]),val))
        result=[{'judge_signature':sig,'split':split,'axis':axis,'n':len(pairs),'agreement':mean([int(x==y) for x,y in pairs]),'kappa':kappa([x for x,y in pairs],[y for x,y in pairs]),'mae':mean([abs(x-y) for x,y in pairs]),'rubric_version':v,'score_max':maximum,'weighted_kappa':weighted_kappa([x for x,y in pairs],[y for x,y in pairs],maximum),'normalized_mae':mean([abs(x-y)/maximum for x,y in pairs])} for (sig,split,axis,v,maximum),pairs in comparisons.items()]
        write_csv(output/'human_agreement.csv',result,['judge_signature','split','axis','rubric_version','score_max','n','agreement','kappa','weighted_kappa','mae','normalized_mae'])
    (output/'manifests.json').write_text(json.dumps(manifests,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Merged',len(pred),'predictions,',len(judge),'judgments; see',output)
if __name__=='__main__': main()
