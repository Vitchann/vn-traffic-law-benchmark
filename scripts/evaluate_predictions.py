"""Independent Python scoring of existing prediction ZIPs/directories."""
import argparse,csv,json,statistics,sys,collections,importlib.metadata
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from vntlqa.data import load_data,load_json,digest,sha,select
from vntlqa.prediction_inputs import collect_prediction_files,inventory
from vntlqa.automatic_metrics import automatic,bleu_from_counts,METRICS,COUNT_FIELDS,EXTRA_FIELDS,BertMetric

def mean(v): return statistics.mean(v) if v else None

def write_csv(path,rows,fields):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def evaluate(root,paths,output,cohort='smoke',experiment='E1',scope='silver',bertscore=True,
             bert_revision=None,device=None,batch_size=8,bert_factory=BertMetric):
    root,output=Path(root),Path(output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError('Choose a new/empty output directory; prior evaluations are immutable.')
    q,meta,t,data=load_data(root)
    cfg=load_json(root/'configs'/'metrics.json')
    if bertscore and cohort not in ('smoke','calibration_dev','temporal_smoke','temporal_calibration_dev') and not (bert_revision or cfg['bertscore']['revision']):
        raise ValueError('Pin the BERTScore model revision from smoke/dev before evaluation of held-out data.')
    with collect_prediction_files(paths) as manifests:
        runs=inventory(manifests,data,meta,t,cohort,experiment,scope)
    temporal_sha=sha(root/'dataset'/'temporal_review.csv')
    rows=[]; plan_meta={}
    for sig,run in sorted(runs.items()):
        mf=run['manifest']
        if scope=='gold' and mf.get('temporal_sha256') not in (None,temporal_sha):
            raise ValueError('Temporal snapshot differs.')
        expected=set(select(meta,t,mf['cohort'],mf['experiment']))
        planned=run['planned']
        if scope=='gold':
            expected={i for i in expected if t.get(i,{}).get('review_status')=='approved'}
            planned=planned & expected
        if not expected: continue
        plan_meta[sig]={'manifest':mf,'planned_ids':sorted(planned),'cohort_ids':sorted(expected),
                        'prediction_hashes':{i:digest(r) for i,r in sorted(run['rows'].items()) if i in expected}}
        for i in sorted(expected):
            pred=run['rows'].get(i)
            row={'signature':sig,'model':mf['model_key'],'experiment':mf['experiment'],'cohort':mf['cohort'],
                 'scope':scope,'split':meta[i]['split'],'id':i,'prediction_id':pred['prediction_id'] if pred else '',
                 'prediction_hash':digest(pred) if pred else '', 'planned':int(i in planned),
                 'status':pred['status'] if pred else ('missing' if i in planned else 'shard_not_received'),
                 'finish_reason':pred.get('finish_reason','') if pred else '',
                 'bertscore_status':'not_scored'}
            if pred and pred['status']=='ok' and pred.get('answer','').strip():
                ref,basis=(t[i]['reference_answer'],t[i]['reference_evidence']) if scope=='gold' else (q[i]['Câu trả lời'],q[i]['Căn cứ pháp lý'])
                row.update(automatic(pred['answer'],ref,basis))
                row['bertscore_status']='pending' if bertscore else 'disabled'
            elif pred and pred['status']=='ok': row['status']='empty_answer'
            rows.append(row)
    if not rows: raise ValueError('No eligible questions (gold requires approved temporal review).')
    bert_info={'enabled':False,'reason':'explicitly disabled'}
    if bertscore:
        candidates=[r for r in rows if r['bertscore_status']=='pending']
        if candidates:
            scorer=bert_factory(cfg['bertscore'],revision=bert_revision,device=device,batch_size=batch_size)
            bert_info=dict(scorer.info,enabled=True)
            # Batches avoid holding all embeddings or all text tensors at once.
            for start in range(0,len(candidates),max(batch_size,1)*16):
                part=candidates[start:start+max(batch_size,1)*16]
                pairs=[]
                for r in part:
                    i=r['id'];ref=t[i]['reference_answer'] if scope=='gold' else q[i]['Câu trả lời']
                    pairs.append((runs[r['signature']]['rows'][i]['answer'],ref))
                for r,score in zip(part,scorer.score(pairs),strict=True): r.update(score)
                print(f'BERTScore {min(start+len(part),len(candidates))}/{len(candidates)}',flush=True)
        else: bert_info={'enabled':True,'reason':'no eligible answers'}
    groups=collections.defaultdict(list)
    # Report both whole-cohort and split-specific rows. Never average across signatures.
    for r in rows:
        groups[(r['signature'],'ALL')].append(r)
        groups[(r['signature'],r['split'])].append(r)
    summaries=[]
    for (sig,split),rs in sorted(groups.items()):
        a=rs[0]
        d={k:a[k] for k in ('signature','model','experiment','cohort','scope')}
        d.update(split=split,expected=len(rs),planned=sum(r['planned'] for r in rs),
                 received=sum(bool(r['prediction_id']) for r in rs),success=sum(r['status']=='ok' for r in rs),
                 length_cap=sum(r['finish_reason']=='length' for r in rs),
                 missing=sum(r['status'] in ('missing','shard_not_received') for r in rs))
        d['coverage']=d['success']/d['expected']
        for k in METRICS:
            vals=[r[k] for r in rs if r.get(k) is not None]
            d[k+'_mean']=mean(vals);d[k+'_n']=len(vals)
        valid=[r for r in rs if r.get('bleu') is not None]
        d['corpus_bleu']=bleu_from_counts({k:sum(r[k] for r in valid) for k in COUNT_FIELDS}) if valid else None
        d['bertscore_too_long']=sum(r['bertscore_status']=='too_long' for r in rs)
        summaries.append(d)
    fields=['signature','model','experiment','cohort','scope','split','id','prediction_id','prediction_hash','planned','status','finish_reason','bertscore_status',*METRICS,*EXTRA_FIELDS,*COUNT_FIELDS]
    summary_fields=['signature','model','experiment','cohort','scope','split','expected','planned','received','success','length_cap','missing','coverage','corpus_bleu','bertscore_too_long']+[k+s for k in METRICS for s in ('_mean','_n')]
    output.mkdir(parents=True,exist_ok=True)
    write_csv(output/'metrics.csv',rows,fields)
    write_csv(output/'summary.csv',summaries,summary_fields)
    manifest={'kind':'automatic_evaluation','metrics_config':cfg,'metrics_version':cfg['metrics_version'],
              'dataset_sha256':data['dataset_sha256'],'metadata_sha256':data['metadata_sha256'],
              'temporal_sha256':temporal_sha if scope=='gold' else None,'cohort':cohort,'experiment':experiment,
              'scope':scope,'bertscore':bert_info,'inputs':plan_meta,
              'code_sha256':digest({f.name:sha(f) for f in sorted((root/'src'/'vntlqa').glob('*.py'))}),
              'entrypoint_sha256':sha(root/'scripts'/'evaluate_predictions.py'),
              'files':{n:sha(output/n) for n in ('metrics.csv','summary.csv')}}
    (output/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'Evaluated {sum(r["status"]=="ok" for r in rows)} successful / {len(rows)} expected rows; {len(runs)} signatures. {output}')
    return summaries

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--incoming',type=Path,nargs='+',default=[ROOT/'results'/'incoming'])
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--cohort',default='smoke');p.add_argument('--experiment',default='E1',choices=['E1','E2','E3','E4'])
    p.add_argument('--scope',default='silver',choices=['silver','gold'])
    p.add_argument('--skip-bertscore',action='store_true',help='Explicit diagnostic-only run; no inferred BERTScore.')
    p.add_argument('--bert-revision');p.add_argument('--device',choices=['cpu','cuda']);p.add_argument('--batch-size',type=int,default=8)
    a=p.parse_args()
    if a.batch_size<1:p.error('batch size must be positive')
    evaluate(ROOT,a.incoming,a.output,a.cohort,a.experiment,a.scope,not a.skip_bertscore,a.bert_revision,a.device,a.batch_size)
if __name__=='__main__':main()
