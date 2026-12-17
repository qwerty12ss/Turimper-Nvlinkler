"""Generate an H19 delta, leaving the H15 input and all running engines alone."""
import argparse,hashlib,json,numpy as np,subprocess,tempfile,shutil,sys
from pathlib import Path
D=Path(__file__).resolve().parent
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('base',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--window-dir',type=Path,default=D.parent/'h18_window')
    p.add_argument('--h12',type=Path,default=D.parent/'h12')
    p.add_argument('--context',type=int,choices=[128,256,512],required=True)
    p.add_argument('--compile',action='store_true')
    ns=p.parse_args()
    base=ns.base.resolve();out=ns.out.resolve()
    if out.exists() or out.is_relative_to(base) or out.is_relative_to(D):raise ValueError('new independent output required')
    h=ns.h12.resolve()
    manifest=json.loads((D/'engine.json').read_text())
    for name,digest in manifest['before'].items():
        if sha(base/name)!=digest:raise ValueError('H15 mismatch: '+name)
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage=Path(tmp)/'bundle'
        subprocess.run([sys.executable,'-B',ns.window_dir.resolve()/'prepare.py','--context',str(ns.context),'--h12',h,*(['--compile'] if ns.compile else []),base,stage],check=True)
        for f in manifest['before']:
            if not (stage/f).exists():
                (stage/f).parent.mkdir(exist_ok=True,parents=True)
                shutil.copyfile(base/f,stage/f)
        subprocess.run(['patch','--batch','--fuzz=0','-p1','-i',D/'engine.patch'],cwd=stage,check=True)
        for src in (D/'src').glob('*.py'):shutil.copyfile(src,stage/src.name)
        for name,length in [('all_0_3',545),('path',32)]:
            weights=np.asarray(json.loads((D/'src'/(name+'.json')).read_text()),dtype='<f4')
            if weights.shape!=(length,) or not np.isfinite(weights).all():raise ValueError('invalid weights')
            np.save(stage/(name+'.npy'),weights,allow_pickle=False)
        for name,digest in manifest['after'].items():
            if sha(stage/name)!=digest:raise ValueError('H19 mismatch: '+name)
        for src in stage.rglob('*.py'):compile(src.read_text(),str(src),'exec')
        if ns.compile:
            for src,dst in [('candidate.cu','candidate.so'),('shortlist.cu','shortlist.so')]:
                subprocess.run(['/usr/local/cuda-13.0/bin/nvcc','-Xcompiler','-fPIC','-O3','--shared','--cudart=shared','-std=c++17','-arch=sm_75','-DH12_TEST=0','-Xptxas=-v','-I'+str(h/'cuda/policy/witness/span'),D/'src'/src,'-o',stage/dst],check=True)
        stage.rename(out)
if __name__=='__main__':main()
