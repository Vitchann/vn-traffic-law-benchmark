"""Paired descriptive deltas for matching model/config/ID/split/reference and judge.
No missing value imputation. CI = percentile paired bootstrap (descriptive).
"""
import csv, json, random, statistics, sys, collections
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
from vntlqa.data import load_data,digest,load_json
from vntlqa.runtime import read_jsonl
P=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results'/'merged'
def ci(vals):
    if len(vals)<2: return None,None
    rng=random.Random(42); n=len(vals)
    means=sorted(statistics.mean(rng.choices(vals,k=n)) for _ in range(1000))
    return means[24],means[974]
def write(name,rows,fields):
    with (P/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def main():
    pred={r['prediction_id']:r for r in read_jsonl(P/'predictions.jsonl')}
    jud=[r for r in read_jsonl(P/'judgments.jsonl') if r['status']=='ok']
    mf=load_json(P/'manifests.json'); _,meta,_,_=load_data(ROOT)
    groups=collections.defaultdict(dict); ambig=set()
    for j in jud:
        p=pred[j['prediction_id']]; pm=mf[p['signature']]; jm=mf[j['signature']]
        # Exclude signature's experiment/temporal hash from pairing, but keep model revision/precision/prompt/code/config.
        comparable=digest({k:pm[k] for k in ('model_id','model_revision','model_spec','config','dataset_sha256','metadata_sha256','prompt_sha256','code_sha256','execution_environment')})
        cohort=pm.get('cohort','legacy')
        # Gold E1 từ test có thể ghép E3/E4 từ temporal subset cùng ID.
        if j['scope']=='gold' and cohort in ('test','temporal'): cohort='test_gold'
        key=(p['model_key'],comparable,j['signature'],j['scope'],j['mode'],meta[p['id']]['split'],cohort)
        pair=(p['experiment'],p['id'])
        if pair in groups[key] and groups[key][pair]!=j: ambig.add(key)
        groups[key][pair]=j
    output=[]
    for key,items in groups.items():
        if key in ambig: continue
        model,signature,js,scope,mode,split,cohort=key
        for left,right in [('E1','E2'),('E1','E3'),('E3','E4')]:
            if (left,right)!=('E1','E2') and scope!='gold': continue
            a={i:j for (e,i),j in items.items() if e==left}; b={i:j for (e,i),j in items.items() if e==right}
            if not a or not b: continue
            ids=sorted(a.keys()&b.keys())
            for axis in ('K','P','C','R'):
                vals=[b[i]['scores'][axis]-a[i]['scores'][axis] for i in ids if a[i]['scores'][axis] is not None and b[i]['scores'][axis] is not None]
                lo,hi=ci(vals)
                output.append({'model':model,'model_config_hash':signature,'judge_signature':js,'scope':scope,'mode':mode,'split':split,'cohort':cohort,'comparison':right+'-'+left,'axis':axis,'left_n':len(a),'right_n':len(b),'matched_ids':len(ids),'scored_pairs':len(vals),'mean_delta':statistics.mean(vals) if vals else None,'ci95_low':lo,'ci95_high':hi})
    write('paired_deltas.csv',output,['model','model_config_hash','judge_signature','scope','mode','split','cohort','comparison','axis','left_n','right_n','matched_ids','scored_pairs','mean_delta','ci95_low','ci95_high'])
    # Corpus-level diagnostic reference similarity, per condition and split.
    g=collections.defaultdict(dict)
    for j in jud:
        p=pred[j['prediction_id']]
        g[(p['signature'],j['scope'],meta[p['id']]['split'])][p['prediction_id']]=j['signals']
    diagnostics=[]
    for (sig,scope,split),data in g.items():
        row={'signature':sig,'scope':scope,'split':split,'n':len(data)}
        for k in ('rouge_l','explicit_document_article','explicit_vnd_amounts'):
            vals=[v[k] if k=='rouge_l' else v[k]['f1'] for v in data.values()]
            vals=[v for v in vals if v is not None]
            row[k+'_mean']=statistics.mean(vals) if vals else None; row[k+'_n']=len(vals)
        diagnostics.append(row)
    write('diagnostic_metrics.csv',diagnostics,['signature','scope','split','n']+[x for k in ('rouge_l','explicit_document_article','explicit_vnd_amounts') for x in (k+'_mean',k+'_n')])
    print('Paired analyses:',len(output),'| Diagnostic groups:',len(diagnostics),'| ambiguous groups skipped:',len(ambig))
if __name__=='__main__':main()
