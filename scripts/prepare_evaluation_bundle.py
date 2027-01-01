"""Build a deterministic evaluation-only runtime; never replace the pinned inference ZIP."""
import zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
out=ROOT/'notebooks'/'evaluation'/'vntlqa-eval-v2.zip'
out.parent.mkdir(parents=True,exist_ok=True)
files=[]
for folder in ('dataset','configs','src'):
    files.extend(p for p in (ROOT/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name!='basis_audit_v3.csv')
files.extend(ROOT.glob('requirements-*.txt'))
files.extend(ROOT/'scripts'/name for name in ('evaluate_predictions.py','merge_results.py','analyze_pairs.py'))
with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in sorted(files):
        info=zipfile.ZipInfo(p.relative_to(ROOT).as_posix(),(2027,1,1,0,0,0))
        info.compress_type=zipfile.ZIP_DEFLATED
        z.writestr(info,p.read_bytes(),compresslevel=6)
print(out)
