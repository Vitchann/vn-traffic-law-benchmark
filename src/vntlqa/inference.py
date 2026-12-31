from pathlib import Path
from .data import load_data,select,build_prompt,digest,sha
from .runtime import load_config,versions,open_run,read_jsonl,line_write,seed_for
from .model import Model,revision_of,ContextOverflow,IncompleteOutput

def run(root,base,run_name,model_key,experiment,cohort,shard_id=0,shard_count=1,reasoning=False,revision=None,retry_failed=False,model_factory=Model,resolve_revision=revision_of):
    root=Path(root); spec=load_config(root,'models')[model_key].copy()
    cfg=load_config(root,'common'); prompts=load_config(root,'prompts')
    if spec['group']=='judge': raise ValueError('Judge must use judge notebook')
    if spec.get('quantization'): cfg['quantization']=spec['quantization']
    if spec.get('max_new_tokens'): cfg['max_new_tokens']=spec['max_new_tokens']
    if reasoning:
        if spec['adapter'] not in ('qwen3','r1'): raise ValueError('Unsupported reasoning mode')
        cfg.update(load_config(root,'reasoning'))
    if spec['adapter']=='r1' and not reasoning: raise ValueError('R1 requires reasoning config')
    if revision: spec['revision']=revision
    q,m,t,manifest=load_data(root)
    ids=select(m,t,cohort,experiment,shard_id,shard_count)
    if not ids: raise ValueError('No samples in cohort/shard. For temporal experiments, approve temporal_review.csv, rebuild bundle.')
    # E1/E2 do not receive gold data. Selection may still depend on approved temporal cohort.
    rev=resolve_revision(spec)
    core={'kind':'prediction','model_key':model_key,'model_id':spec['id'],'model_revision':rev,'experiment':experiment,'config':cfg,'model_spec':spec,'prompt_sha256':digest(prompts),'code_sha256':digest({p.name:sha(p) for p in sorted((root/'src'/'vntlqa').glob('*.py'))}),'dataset_sha256':manifest['dataset_sha256'],'metadata_sha256':manifest['metadata_sha256'],'temporal_sha256':sha(root/'dataset'/'temporal_review.csv') if experiment in ('E3','E4') or cohort.startswith('temporal') else None}
    # Cohort-separated signatures: never collapse repeated smoke/calibration/full rows.
    core['cohort']=cohort
    env=versions(); core['execution_environment']=env
    signature=digest(core); run_manifest=dict(core,signature=signature,cohort=cohort,shard_id=shard_id,shard_count=shard_count,planned_ids=ids,environment=env)
    path=open_run(base,run_name,run_manifest); output=path/'predictions.jsonl'
    last={r['prediction_id']:r for r in read_jsonl(output)}
    keys={i:digest({'signature':signature,'id':i,'seed':seed_for(cfg['seed'],i)}) for i in ids}
    todo=[i for i in ids if keys[i] not in last or (retry_failed and last[keys[i]]['status']!='ok')]
    if not todo: print('Run completed (no pending IDs).'); return path
    model=model_factory(spec,cfg,rev)
    for n,i in enumerate(todo,1):
        prompt=build_prompt(q[i],t.get(i),experiment,prompts)
        row={'prediction_id':keys[i],'id':i,'signature':signature,'model_key':model_key,'experiment':experiment,'seed':seed_for(cfg['seed'],i),'prompt_sha256':digest(prompt)}
        try:
            row.update(model.generate(prompt,row['seed'])); row['status']='ok'
        except (ContextOverflow,IncompleteOutput) as e:
            if isinstance(e,IncompleteOutput): row.update(e.record)
            row.update(status='context_overflow' if isinstance(e,ContextOverflow) else 'incomplete_output',error=str(e))
        except Exception as e:
            row.update(status='error',error=f'{type(e).__name__}: {e}')
            try:
                import torch
                if torch.cuda.is_available(): torch.cuda.empty_cache()
            except ImportError: pass
        line_write(output,row)
        print(f'{n}/{len(todo)} {i} {row["status"]}',flush=True)
        if row['status']=='error' and any(x in row.get('error','').lower() for x in ('out of memory','cuda error','device-side assert')):
            print('Dừng sau lỗi GPU; đã lưu trạng thái. Không đổi cấu hình giữa run.',flush=True)
            break
    return path
