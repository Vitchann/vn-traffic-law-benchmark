"""Read original prediction folders / Drive ZIPs without altering them."""
from pathlib import Path
from contextlib import contextmanager
from tempfile import TemporaryDirectory
from .data import load_json, digest, select
from .runtime import extract_zip, read_jsonl

@contextmanager
def collect_prediction_files(paths):
    with TemporaryDirectory(prefix='vntlqa_input_') as tmp:
        manifests = set()
        archives = set()
        for item in paths:
            p = Path(item).resolve()
            if p.is_dir():
                manifests.update(p.rglob('manifest.json'))
                archives.update(p.rglob('*.zip'))
            elif p.suffix.lower() == '.zip' and p.is_file():
                archives.add(p)
            elif p.name in ('predictions.jsonl', 'manifest.json') and p.is_file():
                manifests.add(p.parent / 'manifest.json')
            else:
                raise ValueError(f'Invalid prediction source: {p}')
        for n, p in enumerate(sorted(archives)):
            manifests.update(extract_zip(p, Path(tmp)/str(n)).rglob('manifest.json'))
        files=[f for f in sorted(manifests) if load_json(f).get('kind') == 'prediction']
        if not files:
            raise ValueError('No prediction manifests found. Check input paths.')
        yield files

def inventory(files, data, meta, temporal, cohort=None, experiment=None, scope='silver'):
    if scope not in ('silver','gold'): raise ValueError('Invalid reference scope')
    runs={}
    for f in files:
        mf=load_json(f)
        if mf.get('kind')!='prediction': continue
        if cohort and mf.get('cohort')!=cohort: continue
        if experiment and mf.get('experiment')!=experiment: continue
        if scope=='silver' and mf['experiment'] in ('E3','E4'): continue
        if mf['dataset_sha256']!=data['dataset_sha256'] or mf['metadata_sha256']!=data['metadata_sha256']:
            raise ValueError(f'Dataset mismatch: {f}')
        sig=mf['signature']
        expected=set(select(meta,temporal,mf['cohort'],mf['experiment'],
                            mf.get('shard_id',0),mf.get('shard_count',1)))
        planned=set(mf['planned_ids'])
        if planned!=expected or len(planned)!=len(mf['planned_ids']):
            raise ValueError(f'Plan does not match frozen cohort/shard: {f}')
        core={k:v for k,v in mf.items() if k not in ('summary','environment','planned_ids','shard_id','shard_count')}
        run=runs.setdefault(sig,{'manifest':mf,'core':core,'planned':set(),'rows':{}})
        if digest(core)!=digest(run['core']): raise ValueError(f'Conflicting manifest signature: {sig}')
        run['planned'].update(planned)
        last={r['prediction_id']:r for r in read_jsonl(f.parent/'predictions.jsonl')}
        for row in last.values():
            i=row['id']
            if i not in planned or row['signature']!=sig or row['model_key']!=mf['model_key'] or row['experiment']!=mf['experiment']:
                raise ValueError(f'Prediction manifest mismatch: {f}')
            if i in run['rows'] and digest(row)!=digest(run['rows'][i]):
                raise ValueError(f'Conflicting prediction for ID {i}; choose one source')
            run['rows'][i]=row
    if not runs: raise ValueError('No runs match cohort/experiment/scope.')
    return runs
