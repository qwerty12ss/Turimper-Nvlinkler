"""Install a verified overlay on a *stopped* local H19 lab. Never edit H19."""
from pathlib import Path
import hashlib,json,os,shutil,tempfile
F=Path(__file__).resolve().parent
P=F.parent/'qwen4-35b-sm75-tp2-20261204/performance'
A=P/'tp2-H19-draft-1216'
Y=P/'tp2-H25-1217'
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
def install():
    if not (A/'STOP').exists() or Y.exists():raise RuntimeError('Require stopped H19 and unused H25 path')
    m=json.loads((F/'manifest.json').read_text())
    for name,item in m.items():
        p=F/'overlay'/name
        if not p.resolve().is_relative_to((F/'overlay').resolve()) or digest(p)!=item['after'] or digest(A/name)!=item['before']:raise ValueError(name)
    with tempfile.TemporaryDirectory(dir=P) as tmp:
        stage=Path(tmp)/'engine'
        shutil.copytree(A,stage,symlinks=True,ignore=shutil.ignore_patterns('state','__pycache__','*.log','*.jsonl','*.pstats'))
        (stage/'state').mkdir();shutil.copyfile(A/'state/env.json',stage/'state/env.json')
        for n in m:
            p=stage/n
            if p.is_symlink() or not p.resolve().is_relative_to(stage):raise ValueError(n)
            shutil.copyfile(F/'overlay'/n,p)
            if digest(p)!=m[n]['after']:raise ValueError(n)
        (stage/'runtime').write_text(str(Y/'.build')+'\n')
        stage.rename(Y)
if __name__=='__main__':install()
