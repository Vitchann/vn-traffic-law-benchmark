from pathlib import Path
import argparse, zipfile
ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser()
parser.add_argument('--output',type=Path,default=ROOT/'notebooks'/'smoke_test'/'vntlqa-colab-bundle.zip')
out=parser.parse_args().output
out.parent.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for folder in ('dataset','configs','src'):
        for p in sorted((ROOT/folder).rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts and p.name!='basis_audit_v3.csv': z.write(p,p.relative_to(ROOT))
    for p in ROOT.glob('requirements-*.txt'): z.write(p,p.name)
print(out)

