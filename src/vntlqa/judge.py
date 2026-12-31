import json
from pathlib import Path
from .data import load_data,digest,sha,load_json
from .runtime import load_config,versions,open_run,read_jsonl,line_write,seed_for
from .model import Model,revision_of,ContextOverflow,IncompleteOutput
from .evaluation import signals,judge_json

def read_predictions(files,manifest):
    result={}; manifests={}
    for f in files:
        f=Path(f); m=load_json(f.parent/'manifest.json')
        if m['kind']!='prediction' or m['dataset_sha256']!=manifest['dataset_sha256'] or m['metadata_sha256']!=manifest['metadata_sha256']: raise ValueError(f'Input mismatch {f}')
        last={r['prediction_id']:r for r in read_jsonl(f)}
        for k,row in last.items():
            if row['signature']!=m['signature'] or row['id'] not in m['planned_ids']: raise ValueError('Prediction manifest mismatch')
            if k in result and digest(result[k])!=digest(row): raise ValueError(f'Conflicting prediction {k}')
            result[k]=row; manifests[k]=m
    return result,manifests

def run(root,base,run_name,judge_key,pred_files,mode='rule',scope='silver',revision=None,retry_failed=False,model_factory=Model,resolve_revision=revision_of):
    root=Path(root); spec=load_config(root,'models')[judge_key].copy()
    if spec['group']!='judge': raise ValueError('Choose independent judge')
    if mode not in ('plain','rule') or scope not in ('silver','gold'): raise ValueError('Invalid judge mode/scope')
    if revision: spec['revision']=revision
    cfg=load_config(root,'common'); cfg.update(load_config(root,'judge'))
    if spec.get('quantization')=='native':
        cfg['quantization']='native'; cfg.update(do_sample=True,temperature=0.7,top_p=0.8,top_k=20)
    p=load_config(root,'prompts'); q,m,t,manifest=load_data(root)
    predictions,manifests=read_predictions(pred_files,manifest)
    selected={}
    th=sha(root/'dataset'/'temporal_review.csv')
    for k,r in predictions.items():
        if r['status']!='ok': continue
        if scope=='gold':
            if r['id'] not in t or t[r['id']]['review_status']!='approved': continue
            if manifests[k].get('temporal_sha256') not in (None,th): raise ValueError('Temporal annotation snapshot differs')
        elif r['experiment'] in ('E3','E4'): continue
        selected[k]=r
    if not selected: raise ValueError('No successful predictions available for chosen scope')
    rev=resolve_revision(spec)
    core={'kind':'judge','judge_key':judge_key,'judge_id':spec['id'],'judge_revision':rev,'model_spec':spec,'config':cfg,'mode':mode,'scope':scope,'dataset_sha256':manifest['dataset_sha256'],'metadata_sha256':manifest['metadata_sha256'],'temporal_sha256':th if scope=='gold' else None,'prompt_sha256':digest(p),'code_sha256':digest({f.name:sha(f) for f in sorted((root/'src'/'vntlqa').glob('*.py'))})}
    env=versions(); core['execution_environment']=env
    sig=digest(core)
    manifest_out=dict(core,signature=sig,predictions={k:digest(v) for k,v in sorted(selected.items())},environment=env)
    path=open_run(base,run_name,manifest_out); out=path/'judgments.jsonl'; last={r['judge_record_id']:r for r in read_jsonl(out)}
    def row_id(k): return digest({'judge_signature':sig,'prediction_id':k,'prediction_hash':digest(selected[k])})
    todo=[k for k in sorted(selected) if row_id(k) not in last or (retry_failed and last[row_id(k)]['status']!='ok')]
    if not todo: return path
    model=model_factory(spec,cfg,rev)
    for n,k in enumerate(todo,1):
        r=selected[k]; i=r['id']; question=q[i]
        if scope=='gold':
            tr=t[i]; ref=tr['reference_answer']; basis=tr['reference_evidence']
            reference={'quality':'gold','reference_date':tr['reference_date'],'reference_answer':ref,'reference_evidence':basis,'reference_citations':json.loads(tr['reference_citations_json']),'event_date':tr['event_date'],'transition_rule':tr['transition_rule'],'comparison_date':tr['comparison_date'],'comparison_answer':tr['comparison_answer'],'comparison_evidence':tr['comparison_evidence'],'comparison_citations':json.loads(tr['comparison_citations_json']) if tr['comparison_citations_json'] else []}
        else:
            ref=question['Câu trả lời']; basis=question['Căn cứ pháp lý']
            reference={'quality':'silver','reference_answer':ref,'reference_basis_unverified':basis}
        s=signals(r['answer'],ref,basis)
        payload={'question':question['Câu hỏi'],'candidate_answer':r['answer'],'reference':reference}
        if mode=='rule': payload['diagnostic_rule_signals']=s
        prompt=p['judge']+'\n'+json.dumps(payload,ensure_ascii=False)
        row={'judge_record_id':row_id(k),'prediction_id':k,'prediction_hash':digest(r),'signature':sig,'id':i,'judge_key':judge_key,'scope':scope,'mode':mode,'signals':s,'prompt_sha256':digest(prompt)}
        try:
            generated=model.generate(prompt,seed_for(cfg['seed'],k)); raw=generated.pop('answer')
            row.update(generated); row['raw_judge_json']=raw
            row['scores']=judge_json(raw,scope); row['status']='ok'
        except (ValueError,TypeError) as e: row.update(status='context_overflow' if isinstance(e,ContextOverflow) else 'incomplete_output' if isinstance(e,IncompleteOutput) else 'parse_error',error=str(e))
        except Exception as e: row.update(status='error',error=f'{type(e).__name__}: {e}')
        line_write(out,row); print(f'{n}/{len(todo)} {i} {row["status"]}',flush=True)
    return path
